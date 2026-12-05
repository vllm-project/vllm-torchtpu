# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The model runner for megakernel programs.

``MegakernelModelRunner`` owns the vLLM contract -- request lifecycle and
async output -- and hands every step to the program (``megakernel.program``)
as host rows: no attention metadata, logits, sampler or drafter for the rows
the program computes. The program chooses the tokens in its ops and keeps
each request's next input on the device.

It reuses ``TPUModelRunner`` for the persistent batch, the KV-cache
allocation and the stock model. The runner loads the model's own weights
(``load_format`` in the loader config) and splits each step by request
(:func:`split_row`): the stock forward computes the prompt rows' known tokens
up to each prompt's next-to-last one and samples nothing; then, in the same
step and over the same KV pools, the program computes every decoding request
and each prompt whose chunk reached its last token, as an ordinary row that
samples the first token. The family hands the program the stock model's
weight arrays (``ProgramFamily.share_weights``). A program that prefills
(``Capabilities.prefills``) computes the prompt rows too, and the stock
forward never runs.

Ported from Inferact/google-vllm-torchtpu-agentx (k31p-agentx)
``src/vllm_torchtpu/megakernel/runner.py``, with the Kimi-K3 KV-spec and
index-cache code moved behind the families and the pipeline stages left out.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
from typing import TYPE_CHECKING, Any, cast

import torch
from torch_tpu._internal import execution_mode
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheSpec
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.megakernel import (
    backend,
    loader,  # noqa: F401  (registers the load format)
)
from vllm_torchtpu.megakernel.config import MegakernelEngineConfig
from vllm_torchtpu.megakernel.program import (
    KVGroup,
    MegakernelProgram,
    RequestInput,
    SamplingSpec,
    StepInput,
)
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import (
    AsyncPreResults,
    AsyncTPUCopyState,
    AsyncTPUModelRunnerOutput,
)
from vllm_torchtpu.utils import synchronize_tensors

if TYPE_CHECKING:
    from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadataBuilder

logger = init_logger(__name__)


@dataclasses.dataclass
class MegakernelStepState:
    """What ``sample_tokens`` needs from a megakernel step."""

    scheduler_output: SchedulerOutput
    tokens: torch.Tensor  # [>= rows, width] device int32, -1 padded
    num_draft_per_req: dict[int, int]


def split_row(
    computed: int, scheduled: int, num_tokens: int
) -> tuple[int, tuple[int, int] | None]:
    """A request's work in a split step: the tokens the stock forward
    computes from ``computed`` (the known tokens before the last one: a
    prompt chunk, or a preempted request computing again), and the
    program's ``(computed, scheduled)`` when the step reaches the last known
    token (None: a partial chunk, no token this step). A decoding request is
    the program's alone; a prompt's last token is a program row."""
    last = num_tokens - 1
    stock = max(min(computed + scheduled, last) - computed, 0)
    if scheduled <= 0 or computed + scheduled < num_tokens:
        return stock, None
    start = computed + stock
    return stock, (start, computed + scheduled - start)


# KV plan rounds, and the bytes a shrunk plan leaves beside the reloaded ones.
_PLAN_ROUNDS = 3
_PLAN_SLACK = 1 << 27


def _in_use() -> int:
    """Bytes in use on this worker's device."""
    import jax

    return int((jax.local_devices()[0].memory_stats() or {}).get("bytes_in_use", 0))


def _same_kv(a: Any, b: Any) -> bool:
    """Whether two KV cache configs allocate the same pool."""
    return a.num_blocks == b.num_blocks and a.kv_cache_tensors == b.kv_cache_tensors


def build_program(vllm_config: Any, tp_rank: int) -> MegakernelProgram:
    """The program ``vllm_config`` selects on TP rank ``tp_rank``, from the
    model's family."""
    from vllm_torchtpu.megakernel import bridge

    bridge.install()
    config = MegakernelEngineConfig.from_vllm_config(vllm_config)
    return backend.family(vllm_config).build(config, vllm_config, tp_rank)


class MegakernelModelRunner(TPUModelRunner):
    """See the module docstring."""

    def __init__(
        self, vllm_config: Any, device: Any, *args: Any, **kwargs: Any
    ) -> None:
        if not backend.selected(vllm_config):
            raise RuntimeError(
                "MegakernelModelRunner needs the megakernel backend "
                "(--load-format megakernel)"
            )
        capabilities = backend.capabilities(vllm_config)
        assert capabilities is not None
        self._capabilities = capabilities
        # The program computes a split step's prompt rows (no stock forward).
        self._prefills = capabilities.prefills
        # The last token-less prefill step's tokens copy (sample_tokens).
        self._prefill_fence: Any = None
        # With DSpark: the stock draft model, for the context KV the stock
        # forward's prompt rows leave the draft layers.
        self._context_drafter: Any = None
        # Set while the stock forward of a split step runs on its rows (the
        # batch's states are already this step's).
        self._stock_view = False
        # The KV cache config :meth:`plan_kv_cache` allocated and warmed.
        self._planned_kv: Any = None
        super().__init__(vllm_config, device, *args, **kwargs)
        self.program: MegakernelProgram | None = None
        # Finished and preempted requests not yet handed to the program: the
        # scheduler can report them on a zero-token step, which returns before
        # the program runs. vLLM recomputes a preempted request when it resumes.
        self._finished_req_ids_pending: set[str] = set()
        # The stock arrays the program does not read are freed (a program that
        # prefills): the stock model cannot run.
        self._stock_released = False

    # ------------------------------------------------------------ setup
    def _init_speculative_decoding(self) -> None:
        """The program drafts, verifies and accepts in its own ops; with
        DSpark the stock draft model only writes the context KV of the prompt
        rows the stock forward computes."""
        self.drafter = None
        self.rejection_sampler = None
        self._context_drafter = None
        spec = self.speculative_config
        if spec is not None and spec.method == "dspark":
            from vllm_torchtpu.spec_decode.dspark import DSparkProposer

            self._context_drafter = DSparkProposer(self, self.vllm_config)

    @property
    def _is_async_drafter(self) -> bool:
        # The stock forward of a split step keeps its chunks' aux hidden
        # states for the context drafter.
        return self._stock_view and self._context_drafter is not None

    @property
    def _async_drafter(self) -> Any:
        return self._context_drafter

    def load_model(self) -> None:
        """The stock model with its weights, the cache layers it lacks, and
        the program, which the family hands the stock weight arrays."""
        family = backend.family(self.vllm_config)
        self._load_stock_model()
        # A loaded draft model's layers declare their own caches.
        self._extra_kv_layers = None
        if self._context_drafter is None:
            with set_vllm_model_wrapper_context(
                mesh=self.mesh, vllm_config=self.vllm_config
            ):
                self._extra_kv_layers = family.register_kv_layers(self.vllm_config)
        self.program = build_program(self.vllm_config, get_tensor_model_parallel_rank())
        with self._program_eager_mode():
            family.share_weights(self.program, self.model)
        if self._context_drafter is not None:
            # After the program's own operands: the expert-TP copy's build
            # needs the room the draft model would take.
            draft_model = self._load_context_drafter()
            with self._program_eager_mode():
                family.share_draft_weights(self.program, draft_model)
        if self._prefills:
            # No stock forward runs: what the program does not read in place
            # only takes HBM.
            models = [self.model]
            if self._context_drafter is not None:
                models.append(self._context_drafter.draft_model)
            family.release_stock(self.program, models)
            self._stock_released = True

    def _load_stock_model(self) -> None:
        """The model with its weights, through the stock runner and the
        loader config's ``load_format`` (default ``auto``)."""
        megakernel = self.load_config
        options = backend.loader_options(self.vllm_config)
        self.load_config = dataclasses.replace(
            megakernel,
            load_format=options.get("load_format", "auto"),
            model_loader_extra_config={},
        )
        try:
            super().load_model()
        finally:
            self.load_config = megakernel

    def _load_context_drafter(self) -> Any:
        """The stock DSpark draft model with its weights (the stock model's
        load format), sharing the target's embedding and head; the target
        keeps the aux hidden states of the draft's layers."""
        from vllm_torchtpu.model_loader_patches import evict_loaded_weights_page_cache
        from vllm_torchtpu.runner import utils as runner_utils

        options = backend.loader_options(self.vllm_config)
        megakernel = self.vllm_config.load_config
        self.vllm_config.load_config = dataclasses.replace(
            megakernel,
            load_format=options.get("load_format", "auto"),
            model_loader_extra_config={},
        )
        try:
            self._context_drafter.load_model(self.model)
        finally:
            self.vllm_config.load_config = megakernel
        draft_model = self._context_drafter.draft_model
        runner_utils.relayout_rope_tables(draft_model)
        evict_loaded_weights_page_cache()
        # Its kernels prebuilt as the stock runner's drafter's.
        self.drafter = self._context_drafter
        try:
            self._initialize_attention_kernels(force=True)
        finally:
            self.drafter = None
        return draft_model

    def _initialize_attention_kernels(self, force: bool = False) -> None:
        """The stock attention kernels read the processed weights: none once
        the stock arrays are released (a program that prefills)."""
        if not self._stock_released:
            super()._initialize_attention_kernels(force)

    def profile_run(self, num_tokens: int) -> None:
        """The stock profile of the model's forward, under ``execute_model``'s
        no_grad (dynamo guards on grad mode, so graphs it precompiles
        otherwise compile again at their first step). With a program that
        prefills the stock forward never runs: the KV budget is the HBM left
        under the utilization cap, less what its programs need resident
        (:meth:`plan_kv_cache`)."""
        if self._prefills:
            return None
        with torch.no_grad():
            return super().profile_run(num_tokens)

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        """The layers' specs as the model's family allocates them."""
        return backend.family(self.vllm_config).kv_cache_spec(
            super().get_kv_cache_spec()
        )

    def plan_kv_cache(self, available: int, to_kv: Any) -> int:
        """The KV bytes (of ``available``, under the utilization cap) that
        leave the program's decode and prefill programs room to stay resident
        together (a program that prefills). Allocates the pool vLLM would
        allocate for ``to_kv(available)`` bytes and warms every program op on
        it; when a second warm run reloads some (the most of any rank), the
        pool shrinks and the plan repeats: by half the bytes reloaded the first
        time (an upper bound: the runtime unloads whole programs, and a reload
        unloads others in turn), by all of them after. The pool is kept for
        :meth:`initialize_kv_cache` when vLLM asks for the same."""
        if not self._prefills:
            return available
        from vllm.distributed import get_tp_group
        from vllm.v1.core.kv_cache_utils import get_kv_cache_configs

        assert self.program is not None
        spec = self.get_kv_cache_spec()
        for round_ in range(_PLAN_ROUNDS):
            (config,) = get_kv_cache_configs(
                self.vllm_config, [spec], [to_kv(available)]
            )
            config.kv_cache_layout = self.vllm_config.cache_config.kv_cache_layout
            before = _in_use()
            self.initialize_kv_cache(config)
            pool = _in_use() - before
            with torch.no_grad(), self._program_eager_mode():
                short = torch.tensor([self.program.warmup(strict=False)])
            torch.distributed.all_reduce(
                short, torch.distributed.ReduceOp.MAX, group=get_tp_group().cpu_group
            )
            logger.info(
                "Megakernel KV plan: %d blocks, program ops reloaded %.3f GiB",
                config.num_blocks,
                int(short) / 2**30,
            )
            if not int(short):
                self._planned_kv = config
                return available
            self._release_kv_cache(pool)
            available -= (int(short) if round_ else int(short) // 2) + _PLAN_SLACK
        return available

    def _release_kv_cache(self, pool: int) -> None:
        """Free the pool :meth:`plan_kv_cache` allocated (``pool`` bytes): the
        program's binding and ops, every layer's views of it, the runner's
        tensors (raises unless that frees the pool's bytes)."""
        import gc

        assert self.program is not None
        before = _in_use()
        self.program.release_kv_caches()
        context = self.vllm_config.compilation_config.static_forward_context
        assert self.kv_cache_config is not None
        for group in self.kv_cache_config.kv_cache_groups:
            for name in group.layer_names:
                layer = context[name]
                for attr in ("_bound_cache", "_tpu_raw_cache", "_tpu_scale_pool"):
                    if getattr(layer, attr, None) is not None:
                        setattr(layer, attr, None)
        self.kv_caches = []
        for attr in ("kv_cache_raw_tensors", "_kv_cache_bundle"):
            if getattr(self, attr, None) is not None:
                setattr(self, attr, None)
        gc.collect()
        # The ops' executables for this pool stay loaded until the runtime
        # needs room: unload them, or they crowd the next pool's ops.
        torch.tpu._clear_cache()  # pyrefly: ignore[missing-attribute]
        freed = before - _in_use()
        if freed < 0.9 * pool:
            raise RuntimeError(
                f"releasing the planned KV pool freed {freed / 2**30:.2f} of "
                f"{pool / 2**30:.2f} GiB"
            )

    def initialize_kv_cache(self, kv_cache_config: Any) -> None:
        planned, self._planned_kv = self._planned_kv, None
        if planned is not None and _same_kv(planned, kv_cache_config):
            return  # allocated, bound and warmed by plan_kv_cache
        if planned is not None:
            self._release_kv_cache(0)
        super().initialize_kv_cache(kv_cache_config)
        self._skip_device_sampling_metadata()
        self._bind_program()

    def _skip_device_sampling_metadata(self) -> None:
        """The program samples from each request's ``SamplingSpec`` (the
        stock forward's logits are never sampled), so the persistent batch
        need not rebuild its device sampling metadata
        and logits-processor state on every batch change. Unread, those
        ``temperature[:num_reqs].copy_(...)`` slice writes (requests with a
        temperature) still run: torch_tpu defers them into the program's next
        op, which then compiles a new executable for every batch size."""
        batch = self.input_batch

        def refresh_metadata() -> None:
            batch.batch_update_builder.get_and_reset(batch.num_reqs)

        batch.refresh_metadata = refresh_metadata

    def _bind_program(self) -> None:
        """Hand the program vLLM's KV caches (as the model's family binds
        them, for every layer vLLM allocated one) and groups (as the attention
        metadata builders see them)."""
        assert self.program is not None
        context = self.vllm_config.compilation_config.static_forward_context
        assert self.kv_cache_config is not None
        allocated = [
            name
            for group in self.kv_cache_config.kv_cache_groups
            for name in group.layer_names
        ]
        caches = backend.family(self.vllm_config).kv_caches(
            {name: context[name] for name in allocated}
        )
        groups: list[list[Any]] = [
            [[], 0] for _ in self.kv_cache_config.kv_cache_groups
        ]
        for group_list in self.attn_groups:
            for group in group_list:
                builder = cast("AttentionMetadataBuilder", group.metadata_builders[0])
                groups[builder.kv_cache_group_id][0] += list(group.layer_names)
                groups[builder.kv_cache_group_id][1] = int(builder.target_block_size)
        widths = [
            int(self.input_batch.block_table[g].get_cpu_tensor().shape[1])
            for g in range(len(groups))
        ]
        self.program.bind_kv_caches(
            caches,
            [
                KVGroup(tuple(names), size, width)
                for (names, size), width in zip(groups, widths, strict=True)
            ],
        )

    @torch.no_grad()
    def capture_model(self) -> None:
        """Compile the stock model's buckets (unless the program prefills:
        the stock forward then never runs) and the program's ops (it warms
        every shape it will run), under ``execute_model``'s no_grad (dynamo
        guards on grad mode)."""
        assert self.program is not None
        if not self._prefills:
            super().capture_model()
            if self._context_drafter is not None:
                self._warm_context_drafter()
        with self._program_eager_mode():
            self.program.warmup()

    def _warm_context_drafter(self) -> None:
        """Compile the context drafter's KV update at the stock forward's
        token buckets (its draft forward never runs), in the input forms a
        split step passes: every draft layer's metadata with its own block
        table, and the aux hidden states either distinct (a prompt's last
        chunk) or one tensor for all (a chunk without decoder replay returns
        one zero tensor per aux layer). torch.compile specializes on which
        inputs alias, so other forms would compile on first use."""
        self._refuse_stock("the stock draft's context KV update")
        drafter = self._context_drafter
        assert drafter is not None and drafter.draft_model is not None
        layers = len(drafter.draft_model.model.layers)
        shapes = [(self.num_reqs_max_model_len, self.max_num_blocks_per_req)]
        most_reqs, most_blocks = (
            self.num_reqs_most_model_len,
            self.num_blocks_per_most_len_req,
        )
        if self.most_model_len is not None:
            assert most_reqs is not None and most_blocks is not None
            shapes.append((most_reqs, most_blocks))
        for num_tokens in self.num_tokens_paddings:
            for num_reqs, num_blocks in shapes:
                hidden, metadata = drafter._dummy_kv_update_inputs(
                    num_tokens, num_reqs, num_blocks
                )
                per_layer = [metadata]
                for _ in range(layers - 1):
                    md = copy.copy(metadata)
                    md.block_tables = metadata.block_tables.clone()
                    per_layer.append(md)
                for aux in (list(hidden), [hidden[0]] * len(hidden)):
                    with set_vllm_model_wrapper_context(
                        mesh=self.mesh, vllm_config=self.vllm_config
                    ):
                        out = drafter._tpu_precompute_and_update_kv_cache(
                            aux, metadata.input_positions, tuple(per_layer)
                        )
                    synchronize_tensors(out, wait=True)

    def _program_eager_mode(self) -> Any:
        """The program's ops run with no deferred eager work fused around
        them (else each surrounding op sequence compiles a new program); the
        stock model keeps the platform's mode."""
        return execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_NEVER)

    def _refuse_stock(self, what: str) -> None:
        """With a program that prefills the engine compiles no stock graph:
        a stock forward would compile one while serving."""
        if self._prefills:
            raise RuntimeError(f"{what} with a program that prefills")

    def _dummy_run(self, *args: Any, **kwargs: Any) -> Any:
        self._refuse_stock("a stock dummy forward")
        return super()._dummy_run(*args, **kwargs)

    # ------------------------------------------------------------ steps
    def _update_states(self, scheduler_output: SchedulerOutput) -> Any:
        if self._stock_view:
            return None
        # The ops choose every token: a request whose sampling parameters they
        # do not implement would be served wrong (the platform refuses it
        # first unless the front end skipped its check).
        for new in scheduler_output.scheduled_new_reqs:
            if new.sampling_params is not None:
                try:
                    self._capabilities.check_sampling(new.sampling_params)
                except ValueError as exc:
                    raise ValueError(f"request {new.req_id}: {exc}") from None
        return super()._update_states(scheduler_output)

    def _flush_disjoint_async_results(self) -> None:
        if not self._stock_view:
            super()._flush_disjoint_async_results()

    # ------------------------------------------------------------ split steps
    def _to_front(self, req_ids: set[str]) -> int:
        """Swap the batch's rows of ``req_ids`` before all others; returns
        their count."""
        batch = self.input_batch
        i, j = 0, batch.num_reqs - 1
        while True:
            while i <= j and batch.req_ids[i] in req_ids:
                i += 1
            while i <= j and batch.req_ids[j] not in req_ids:
                j -= 1
            if i >= j:
                return i
            batch.swap_states(i, j)
            i, j = i + 1, j - 1

    @contextlib.contextmanager
    def _rows_only(self, count: int) -> Any:
        """The stock forward sees the batch's first ``count`` rows only (its
        loops run to ``num_reqs``); the others are hidden from the batch's
        index, which their arrays keep."""
        batch = self.input_batch
        hidden = {
            req_id: batch.req_id_to_index.pop(req_id)
            for req_id in list(batch.req_ids[count : batch.num_reqs])
        }
        self._stock_view = True
        try:
            yield
        finally:
            self._stock_view = False
            batch.req_id_to_index.update(hidden)

    def _run_stock_rows(
        self, scheduler_output: SchedulerOutput
    ) -> dict[str, tuple[int, int]]:
        """The stock forward of a split step (:func:`split_row`) on the rows
        with known tokens to compute, which samples nothing; then the
        program's rows go first in the batch. Returns each program row's
        ``(computed, scheduled)``."""
        batch = self.input_batch
        stock: dict[str, int] = {}
        program: dict[str, tuple[int, int]] = {}
        for req_id in batch.req_ids[: batch.num_reqs]:
            state = self.requests[req_id]
            tokens, row = split_row(
                int(state.num_computed_tokens),
                int(scheduler_output.num_scheduled_tokens.get(req_id, 0)),
                int(state.num_tokens),
            )
            if tokens:
                stock[req_id] = tokens
            if row is not None:
                program[req_id] = row
        if stock and self._prefills:
            # The prompt rows through the program's prefill: the stock
            # forward (and the stock draft's context KV) does not run; the
            # prefill's DSpark context writes the draft layers' rows.
            assert self.program is not None
            with self._program_eager_mode():
                self.program.prefill(self._prompt_rows(stock))
        elif stock:
            count = self._to_front(set(stock))
            view = dataclasses.replace(
                scheduler_output,
                num_scheduled_tokens=stock,
                total_num_scheduled_tokens=sum(stock.values()),
                scheduled_spec_decode_tokens={},
                kv_cache_block_copies=None,
            )
            with self._rows_only(count):
                TPUModelRunner.execute_model(self, view)
                state = self.execute_model_state
                assert state is not None
                if self._context_drafter is not None and state.draft_chunks:
                    # The draft layers' context KV of these rows (the
                    # stock's window of each prompt's computed tokens).
                    self._context_drafter._update_context_kv(state.draft_chunks)
            # Its logits are not sampled: the program computes the last token.
            self.execute_model_state = None
        self._to_front(set(program))
        return program

    def _prompt_rows(self, stock: dict[str, int]) -> list[RequestInput]:
        """The program's prefill rows of a split step: each request with
        tokens before its last known one to compute (``stock``: their count
        from ``computed``)."""
        assert self.kv_cache_config is not None
        batch = self.input_batch
        tables = [
            batch.block_table[g].get_cpu_tensor().numpy()
            for g in range(len(self.kv_cache_config.kv_cache_groups))
        ]
        rows = []
        for i, req_id in enumerate(batch.req_ids[: batch.num_reqs]):
            if req_id not in stock:
                continue
            state = self.requests[req_id]
            rows.append(
                RequestInput(
                    req_id=req_id,
                    computed=int(state.num_computed_tokens),
                    scheduled=stock[req_id],
                    token_ids=batch.token_ids_cpu[i],
                    num_tokens=int(state.num_tokens),
                    num_prompt_tokens=int(state.num_prompt_tokens),
                    block_tables=tuple(table[i] for table in tables),
                    replay_start=int(self._replay_starts.get(req_id, -1)),
                )
            )
        return rows

    def _prepare_step_input(
        self, program_rows: dict[str, tuple[int, int]]
    ) -> StepInput:
        """The program's input for this step: every request of the persistent
        batch and the requests finished or preempted since the program last
        ran. ``program_rows``: the split step's ``(computed, scheduled)`` of
        each row the program computes (others: scheduled 0)."""
        assert self.kv_cache_config is not None
        batch = self.input_batch
        tables = [
            batch.block_table[g].get_cpu_tensor().numpy()
            for g in range(len(self.kv_cache_config.kv_cache_groups))
        ]
        requests = []
        for i, req_id in enumerate(batch.req_ids[: batch.num_reqs]):
            state = self.requests[req_id]
            computed, scheduled = program_rows.get(
                req_id, (int(state.num_computed_tokens), 0)
            )
            requests.append(
                RequestInput(
                    req_id=req_id,
                    computed=computed,
                    scheduled=scheduled,
                    token_ids=batch.token_ids_cpu[i],
                    num_tokens=int(state.num_tokens),
                    num_prompt_tokens=int(state.num_prompt_tokens),
                    block_tables=tuple(table[i] for table in tables),
                    sampling=SamplingSpec.from_sampling_params(
                        state.sampling_params, req_id
                    ),
                    replay_start=int(self._replay_starts.get(req_id, -1)),
                )
            )
        step_input = StepInput(requests, self._finished_req_ids_pending)
        self._finished_req_ids_pending = set()
        return step_input

    def _num_draft_per_req(
        self, step_input: StepInput, scheduler_output: SchedulerOutput
    ) -> dict[int, int]:
        """Drafts each request verifies this step, by batch index, from the
        scheduler's draft slots (vLLM's async placeholders count them)."""
        spec = scheduler_output.scheduled_spec_decode_tokens or {}
        return {
            i: len(spec.get(request.req_id, ()))
            for i, request in enumerate(step_input.requests)
        }

    @torch.no_grad()
    def execute_model(
        self, scheduler_output: SchedulerOutput, intermediate_tensors: Any = None
    ) -> Any:
        if self.execute_model_state is not None:
            raise RuntimeError(
                "State error: sample_tokens() must be called "
                "after execute_model() returns None."
            )
        self._finished_req_ids_pending.update(scheduler_output.finished_req_ids)
        self._finished_req_ids_pending.update(scheduler_output.preempted_req_ids or ())
        return self._execute_program(scheduler_output)

    def _execute_program(self, scheduler_output: SchedulerOutput) -> Any:
        with self._program_eager_mode():
            self._update_states(scheduler_output)
        if self.scheduler_config.async_scheduling:
            self._flush_disjoint_async_results()
        if scheduler_output.total_num_scheduled_tokens == 0:
            return EMPTY_MODEL_RUNNER_OUTPUT
        # Stock first (in the platform's eager mode), the program second: it
        # reads the pools the stock forward wrote.
        program_rows = self._run_stock_rows(scheduler_output)
        step_input = self._prepare_step_input(program_rows)
        assert self.program is not None
        drafts = self._num_draft_per_req(step_input, scheduler_output)
        with self._program_eager_mode():
            output = self.program.step(step_input)
        # pyrefly: ignore[bad-assignment]  (the stock runner's step state)
        self.execute_model_state = MegakernelStepState(
            scheduler_output, output.tokens, drafts
        )
        return None

    def sample_tokens(self, grammar_output: Any = None) -> Any:
        # No grammar bitmask: structured outputs are refused at admission.
        del grammar_output
        state = self.execute_model_state
        self.execute_model_state = None
        if not isinstance(state, MegakernelStepState):
            raise RuntimeError("sample_tokens() without a megakernel step")
        scheduler_output = state.scheduler_output
        num_reqs = self.input_batch.num_reqs
        req_ids = cast(list[str], self.input_batch.req_ids[:num_reqs])
        discard: list[int] = []
        request_seq_lens: list[tuple[int, Any, int, str]] = []
        for i, req_id in enumerate(req_ids):
            req_state = self.requests[req_id]
            seq_len = (
                req_state.num_computed_tokens
                + scheduler_output.num_scheduled_tokens.get(req_id, 0)
            )
            if seq_len < req_state.num_tokens:
                discard.append(i)  # a partial prefill chunk: no token
            else:
                request_seq_lens.append((i, req_state, seq_len, req_id))
        copy_state = None
        if request_seq_lens or not self._prefills:
            copy_state = AsyncTPUCopyState.from_device_chunks(
                [state.tokens], [num_reqs]
            )
            self._prefill_fence = None
        else:
            # A prefill step whose every row is a partial prompt chunk emits
            # no token: the next step does not wait for its window ops (the
            # next window's host work overlaps them). Its tokens' copy, which
            # completes after them, is waited one step later: at most two
            # steps' windows in flight.
            fence = AsyncTPUCopyState.from_device_chunks([state.tokens], [num_reqs])
            if self._prefill_fence is not None:
                self._prefill_fence.wait()
            self._prefill_fence = fence
        self._modify_prev_results()
        # No KV connector (aggregate engines only): drop the stock forward's
        # stage-timing samples, as the stock runner does without one, or they
        # accumulate.
        self._stage_timing.take_samples()
        model_runner_output = ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index=dict(self.input_batch.req_id_to_index),
            sampled_token_ids=[],
            logprobs=None,
            prompt_logprobs_dict={req_id: None for req_id in req_ids},
            pooler_output=[],
        )
        async_output = AsyncTPUModelRunnerOutput(
            model_runner_output=model_runner_output,
            copy_state=copy_state,
            discard_sampled_tokens_req_indices=discard,
        )
        if self.scheduler_config.async_scheduling:
            req_id_to_index_copy = self._update_placeholder(
                discard,
                request_seq_lens,
                {i: i for i in range(num_reqs)},
                state.num_draft_per_req,
            )
            self._pre_async_results = AsyncPreResults(
                req_ids=req_ids,
                # unused: the program keeps its next inputs
                next_tokens_tpu=state.tokens,
                request_seq_lens=request_seq_lens,
                discard_sampled_tokens_req_indices=discard,
                req_id_to_index_copy=req_id_to_index_copy,
                copy_state=copy_state,
                num_draft_per_req=state.num_draft_per_req,
            )
            return async_output
        # Synchronous scheduling: the tokens now, into the persistent batch.
        final_output = async_output.get_output()
        for i, req_state, _, req_id in request_seq_lens:
            tokens = final_output.sampled_token_ids[i]
            if not tokens:
                continue
            index = self.input_batch.req_id_to_index[req_id]
            start = self.input_batch.num_tokens_no_spec[index]
            self.input_batch.token_ids_cpu[index, start : start + len(tokens)] = tokens
            self.input_batch.num_tokens_no_spec[index] = start + len(tokens)
            req_state.output_token_ids.extend(tokens)
        return final_output
