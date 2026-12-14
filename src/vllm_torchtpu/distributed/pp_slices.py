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
"""A pipeline that spans several TPU slices.

The devices of a slice are joined by ICI; two slices are joined only by the
host network. A sliced pipeline is cut into runs of consecutive stages, one
per slice, and the slices may differ in size. One engine drives every
slice's workers, one ``vllm serve`` per host as for any engine of several
hosts, with the hosts numbered slice-major. Every host runs the same number
of workers and every stage has the same number of workers, and engine ranks
keep their stage-major order, so a slice holds a run of consecutive engine
ranks: the P_s stages they make and the H_s hosts they cover, which come
after those of the slices before it.

Each slice is a torch.distributed world of its own, brought up as a
stand-alone deployment of that slice would be: ranks from 0, the slice's
workers alone, a pipeline group of its P_s stages. torch_tpu never sees a
rank or a device of another slice. What spans the engine is layered on top:

  * ``SlicedPipelineGroup`` stands in for vLLM's pipeline group and reports
    a worker's place in the whole pipeline, so model layers and the runner
    see every stage; the group of vLLM's own, the worker's column over its
    slice's stages, stays reachable as ``in_slice`` for code that works
    inside the torch world. It runs no collective: the whole pipeline has no
    torch world for one to run in.
  * ``EngineQueues`` stands in for vLLM's inner data-parallel world group,
    through which a worker joins the engine's message queues: the queues'
    handles go through the start-up rendezvous store instead of a world
    that spans every worker.
  * Stages inside a slice hand activations on over ICI; the hop from the
    last stage of one slice to the first of the next goes over TCP
    (``pp_buffered``, ``pp_dcn_link``).

The two stand-ins are all the state that spans the engine: vLLM's tensor, context
and expert parallel groups lie inside a stage, so inside a slice. Both
stand-ins keep their keys in the rendezvous store under a namespace, which
another engine sharing the store would set apart.
"""

import bisect
import copy
import itertools
from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING, Any, cast

from torch.distributed import PrefixStore, Store
from torch.distributed.constants import default_pg_timeout

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator

# The namespace of an engine's keys in the rendezvous store.
NAMESPACE = "tpu_pp_slices"

# The chunk size and chunk count of a worker's reply queue, as vLLM's
# GroupCoordinator.create_single_reader_mq_broadcasters sizes them.
REPLY_CHUNK_BYTES = 1 << 22
REPLY_CHUNKS = 6


@dataclass(frozen=True)
class PipelineSlices:
    """A pipeline of ``stages`` stages on ``nnodes`` hosts, cut into slices of
    ``ranks[s]`` consecutive engine ranks each, in pipeline order. Every
    stage has world_size // stages workers and every host world_size //
    nnodes, so a slice's stages and hosts follow from its ranks."""

    ranks: tuple[int, ...]
    stages: int
    nnodes: int

    def __post_init__(self) -> None:
        if (
            not self.ranks
            or min(self.ranks) < 1
            or self.stages < 1
            or self.nnodes < 1
            or self.world_size % self.stages
            or self.world_size % self.nnodes
            or any(
                ranks % self.stage_width or ranks % self.devices_per_host
                for ranks in self.ranks
            )
        ):
            raise ValueError(
                f"{self} is not a pipeline cut into slices of whole stages and "
                "hosts: every slice holds at least one rank, the world size is "
                "a multiple of the stages and of the hosts, and every slice's "
                "ranks make whole stages and cover whole hosts"
            )

    @property
    def slices(self) -> int:
        return len(self.ranks)

    @property
    def world_size(self) -> int:
        return sum(self.ranks)

    @property
    def stage_width(self) -> int:
        """The workers of one stage."""
        return self.world_size // self.stages

    @property
    def devices_per_host(self) -> int:
        return self.world_size // self.nnodes

    def _check(self, what: str, value: int, bound: int) -> int:
        """``value``, refused unless it is from 0 to ``bound - 1``."""
        if not 0 <= value < bound:
            raise ValueError(f"{what} {value} is outside 0 to {bound - 1} of {self}")
        return value

    def first_rank_of(self, slice_: int) -> int:
        """The first engine rank of slice ``slice_``."""
        return sum(self.ranks[: self._check("slice", slice_, self.slices)])

    def world_size_of(self, slice_: int) -> int:
        """The workers, and devices, of slice ``slice_``."""
        return self.ranks[self._check("slice", slice_, self.slices)]

    def stages_of(self, slice_: int) -> int:
        return self.world_size_of(slice_) // self.stage_width

    def first_stage_of(self, slice_: int) -> int:
        """The first stage of slice ``slice_`` in the whole pipeline."""
        return self.first_rank_of(slice_) // self.stage_width

    def hosts_of(self, slice_: int) -> int:
        return self.world_size_of(slice_) // self.devices_per_host

    def first_node_of(self, slice_: int) -> int:
        """The first node rank of slice ``slice_``."""
        return self.first_rank_of(slice_) // self.devices_per_host

    def slice_of_rank(self, rank: int) -> int:
        self._check("engine rank", rank, self.world_size)
        return bisect.bisect_right(list(itertools.accumulate(self.ranks)), rank)

    def slice_of_node(self, node_rank: int) -> int:
        self._check("node rank", node_rank, self.nnodes)
        return self.slice_of_rank(node_rank * self.devices_per_host)

    def slice_start(self, rank: int) -> int:
        """The first engine rank of ``rank``'s slice."""
        return self.first_rank_of(self.slice_of_rank(rank))


class SlicedPipelineGroup:
    """Stands in for vLLM's pipeline group on a worker of a sliced pipeline.

    ``in_slice`` is vLLM's group: this worker's column over its slice's
    stages, in ranks of the slice's torch world. This one reports the
    worker's place in the whole pipeline, in engine ranks. It runs no
    collective: the whole pipeline has no torch world for one to run in, so
    code that asks for one fails.

    ``store`` is the start-up rendezvous store, which every host of the
    engine reaches; the hand-off between slices meets through it, under
    ``namespace``. Its ends wait ``timeout`` for each other.
    """

    def __init__(
        self,
        in_slice: Any,
        layout: PipelineSlices,
        engine_rank: int,
        store: Store,
        *,
        timeout: timedelta = default_pg_timeout,
        namespace: str = NAMESPACE,
    ):
        self.in_slice = in_slice
        self.store = PrefixStore(namespace, store)
        self.timeout = timeout
        self.rank = engine_rank
        self.world_size = layout.stages
        slice_ = layout.slice_of_rank(engine_rank)
        self.rank_in_group = layout.first_stage_of(slice_) + int(in_slice.rank_in_group)
        column = engine_rank % layout.stage_width
        self.ranks = [
            stage * layout.stage_width + column for stage in range(layout.stages)
        ]
        if int(in_slice.world_size) != layout.stages_of(slice_):
            raise RuntimeError(
                f"engine rank {engine_rank} has a pipeline group of "
                f"{in_slice.world_size} stages in its torch world, but slice "
                f"{slice_} of {layout} holds {layout.stages_of(slice_)}"
            )
        if (
            not 0 <= self.rank_in_group < layout.stages
            or self.ranks[self.rank_in_group] != engine_rank
        ):
            raise RuntimeError(
                f"engine rank {engine_rank} is stage {in_slice.rank_in_group} of "
                f"slice {slice_} in its torch world, but stage-major engine ranks "
                f"put it at stage {engine_rank // layout.stage_width} of {layout}"
            )

    @property
    def first_rank(self) -> int:
        return self.ranks[0]

    @property
    def last_rank(self) -> int:
        return self.ranks[-1]

    @property
    def is_first_rank(self) -> bool:
        return self.rank == self.first_rank

    @property
    def is_last_rank(self) -> bool:
        return self.rank == self.last_rank

    def destroy(self) -> None:
        self.in_slice.destroy()


def install_sliced_pipeline_group(
    layout: PipelineSlices,
    engine_rank: int,
    store: Store,
    *,
    timeout: timedelta = default_pg_timeout,
    namespace: str = NAMESPACE,
) -> SlicedPipelineGroup:
    """Puts a SlicedPipelineGroup in place of the pipeline group vLLM built
    over this worker's slice; once."""
    from vllm.distributed import parallel_state

    current = parallel_state.get_pp_group()
    if isinstance(current, SlicedPipelineGroup):
        raise RuntimeError(
            f"engine rank {engine_rank} already has a sliced pipeline group"
        )
    group = SlicedPipelineGroup(
        current, layout, engine_rank, store, timeout=timeout, namespace=namespace
    )
    # vLLM types the slot as its own group class; the stand-in defines what
    # readers of the pipeline group use.
    parallel_state._PP = cast("GroupCoordinator", group)
    return group


def in_slice_pipeline_group() -> Any:
    """The pipeline group inside this worker's torch world: its slice's
    stages under a sliced pipeline, the whole pipeline otherwise."""
    from vllm.distributed import parallel_state

    group = parallel_state.get_pp_group()
    if isinstance(group, SlicedPipelineGroup):
        return group.in_slice
    return group


def slice_view(vllm_config: Any, layout: PipelineSlices, slice_master_addr: str) -> Any:
    """A shallow copy of ``vllm_config`` that describes this worker's slice
    as a deployment of its own: the slice's stages, workers and hosts, with
    the first host of the slice as the master of a slice of several hosts.

    vLLM's ``init_distributed_environment`` derives a worker's torch world
    from the current config whenever it spans several hosts: rank, world
    size and the rendezvous address. It runs under this view.

    Raises:
      ValueError: the engine's config is not the one ``layout`` cuts, or
        has more than one data-parallel engine, which a sliced pipeline does
        not run.
    """
    parallel_config = vllm_config.parallel_config
    engine = (
        parallel_config.pipeline_parallel_size,
        parallel_config.world_size,
        parallel_config.nnodes,
    )
    if engine != (layout.stages, layout.world_size, layout.nnodes):
        raise ValueError(
            f"{layout} cuts a pipeline of {layout.stages} stages, "
            f"{layout.world_size} workers and {layout.nnodes} hosts; the engine "
            f"has {engine[0]} stages, {engine[1]} workers and {engine[2]} hosts"
        )
    if parallel_config.data_parallel_size != 1:
        raise ValueError(
            "a sliced pipeline runs one data-parallel engine, got "
            f"data_parallel_size={parallel_config.data_parallel_size}"
        )
    parallel_config = copy.copy(parallel_config)
    slice_ = layout.slice_of_node(parallel_config.node_rank)
    parallel_config.pipeline_parallel_size = layout.stages_of(slice_)
    parallel_config.world_size = layout.world_size_of(slice_)
    parallel_config.nnodes = layout.hosts_of(slice_)
    parallel_config.node_rank -= layout.first_node_of(slice_)
    if layout.hosts_of(slice_) > 1:
        parallel_config.master_addr = slice_master_addr
    view = copy.copy(vllm_config)
    view.parallel_config = parallel_config
    return view


class EngineQueues:
    """Stands in for vLLM's inner data-parallel world group
    (``parallel_state._INNER_DP_WORLD``) on a worker of a sliced pipeline.

    A worker of an engine on several hosts joins the engine's message queues
    through that group (``WorkerProc._init_message_queues``), which hands
    the queues' handles around with collectives over one world of every
    worker. A sliced pipeline has a world per slice, so the handles go
    through the start-up rendezvous store, ``store``, under ``namespace``:
    each exchange is vLLM's ``StatelessProcessGroup`` over the engine's
    ranks on a ``PrefixStore`` of its own. Ranks are engine ranks, numbered
    host by host, ``local_world_size`` a host. Workers get here once their
    models have loaded, minutes apart, so a wait ends after ``timeout``, the
    engine's CPU collective timeout, which the store takes on.
    """

    def __init__(
        self,
        store: Store,
        rank: int,
        world_size: int,
        local_world_size: int,
        *,
        timeout: timedelta = default_pg_timeout,
        namespace: str = NAMESPACE,
    ):
        if (
            world_size < 1
            or not 0 <= rank < world_size
            or local_world_size < 1
            or world_size % local_world_size
        ):
            raise ValueError(
                f"engine rank {rank} of {world_size} workers, {local_world_size} "
                "a host, is not a worker of an engine of whole hosts"
            )
        store.set_timeout(timeout)
        self.store = store
        self.namespace = namespace
        self.timeout = timeout
        self.rank = rank
        self.world_size = world_size
        self.local_world_size = local_world_size

    def _group(self, exchange: str) -> Any:
        """A StatelessProcessGroup of the engine's ranks for one exchange."""
        from vllm.distributed.utils import StatelessProcessGroup

        return StatelessProcessGroup(
            rank=self.rank,
            world_size=self.world_size,
            store=PrefixStore(f"{self.namespace}/{exchange}", self.store),
        )

    def _check_rank(self, what: str, rank: int) -> None:
        if not 0 <= rank < self.world_size:
            raise ValueError(
                f"the {what} {rank} is not one of the engine's {self.world_size} ranks"
            )

    def create_mq_broadcaster(
        self,
        writer_rank: int = 0,
        external_writer_handle: Any = None,
        blocking: bool = True,
    ) -> Any:
        """Joins the queue every worker reads: ``writer_rank`` holds its
        handle, from the process that writes it, and publishes it.

        Ported from vLLM's ``MessageQueue.create_from_process_group``, which
        ``GroupCoordinator.create_mq_broadcaster`` calls. It differs in two
        ways: the writer rank must get ``external_writer_handle``, since this
        stand-in only joins the engine's queue, so it never creates one or
        runs ``in_the_same_node_as``, whose barrier gives up after 30
        seconds; and the handle goes through the store, not the group.
        """
        from vllm.distributed.device_communicators.shm_broadcast import MessageQueue

        self._check_rank("writer rank", writer_rank)
        group = self._group(f"broadcast_{writer_rank}")
        if self.rank == writer_rank:
            if external_writer_handle is None:
                raise NotImplementedError(
                    "a sliced pipeline joins the engine's broadcast queue only; "
                    "its writer rank needs the queue's handle"
                )
            queue = MessageQueue.create_from_handle(external_writer_handle, self.rank)
            group.broadcast_obj(queue.export_handle(), src=writer_rank)
        else:
            handle = self._receive(group, writer_rank, [writer_rank], "broadcast")
            queue = MessageQueue.create_from_handle(handle, self.rank)
        if blocking:
            queue.wait_until_ready()
        return queue

    def create_single_reader_mq_broadcasters(
        self, reader_rank_in_group: int = 0, blocking: bool = False
    ) -> tuple[Any, list[Any]]:
        """Creates this worker's reply queue, which ``reader_rank_in_group``
        reads; that rank gets every worker's handle, in rank order, and the
        others get none.

        Ported from vLLM's
        ``MessageQueue.create_from_process_group_single_reader``, which
        ``GroupCoordinator.create_single_reader_mq_broadcasters`` calls with
        the same sizes. It differs in two ways: a worker's host is
        its rank over ``local_world_size``, not over the platform's device
        count; and the handles go to the reader through the store, one
        broadcast from each worker that only the reader reads, as
        ``StatelessProcessGroup.all_gather_obj`` does for every rank, where
        the original gathers them over the group.
        """
        from vllm.distributed.device_communicators.shm_broadcast import MessageQueue

        reader = reader_rank_in_group
        self._check_rank("reader rank", reader)
        same_node = (
            self.rank // self.local_world_size == reader // self.local_world_size
        )
        queue = MessageQueue(
            n_reader=1,
            n_local_reader=1 if same_node else 0,
            max_chunk_bytes=REPLY_CHUNK_BYTES,
            max_chunks=REPLY_CHUNKS,
        )
        group = self._group(f"reply_{reader}")
        handles: list[Any] = []
        if self.rank == reader:
            ranks = list(range(self.world_size))
            for rank in ranks:
                handles.append(
                    queue.export_handle()
                    if rank == reader
                    else self._receive(group, rank, ranks[rank:], "reply")
                )
        else:
            group.broadcast_obj(queue.export_handle(), src=self.rank)
        if blocking:
            queue.wait_until_ready()
        return queue, handles

    def _receive(self, group: Any, src: int, unread: list[int], queue: str) -> Any:
        """The handle ``src`` broadcasts in ``group``. ``unread`` are the
        ranks whose handles this worker has not received yet, ``src`` first;
        a timeout names those whose handles are not in the store."""
        try:
            return group.broadcast_obj(None, src=src)
        except RuntimeError as exc:
            # The key StatelessProcessGroup.broadcast_obj gives each handle.
            missing = [
                rank
                for rank in unread
                if rank != self.rank
                and not group.store.check(
                    [f"broadcast_from/{rank}/{group.broadcast_recv_src_counter[rank]}"]
                )
            ]
            raise RuntimeError(
                f"engine rank {self.rank} waited "
                f"{self.timeout.total_seconds():g} s for the {queue} queue handles "
                f"of engine ranks {missing or [src]}, which have not published them"
            ) from exc


def install_engine_queues(
    store: Store,
    rank: int,
    world_size: int,
    local_world_size: int,
    *,
    timeout: timedelta = default_pg_timeout,
    namespace: str = NAMESPACE,
) -> EngineQueues:
    """Puts an EngineQueues in place of vLLM's inner data-parallel world
    group on this worker."""
    from vllm.distributed import parallel_state

    queues = EngineQueues(
        store, rank, world_size, local_world_size, timeout=timeout, namespace=namespace
    )
    # vLLM types the slot as its own group class; the stand-in defines the
    # two calls a worker makes on it to join the engine's message queues.
    parallel_state._INNER_DP_WORLD = cast("GroupCoordinator", queues)
    return queues
