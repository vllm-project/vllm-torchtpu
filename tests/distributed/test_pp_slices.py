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
"""A pipeline over several TPU slices: its layout, and the stand-ins for
vLLM's pipeline group and inner data-parallel world on its workers."""

import contextlib
import inspect
import threading
from datetime import timedelta
from types import SimpleNamespace

import pytest
from torch.distributed import HashStore
from vllm.config import ParallelConfig
from vllm.distributed import parallel_state
from vllm.distributed.device_communicators import shm_broadcast
from vllm.distributed.parallel_state import GroupCoordinator

from vllm_torchtpu.distributed import mesh_utils, pp_slices
from vllm_torchtpu.distributed.pp_slices import PipelineSlices

TIMEOUT = 20


def _store():
    """An in-process rendezvous store whose waits give up after TIMEOUT."""
    store = HashStore()
    store.set_timeout(timedelta(seconds=TIMEOUT))
    return store


def _config(slices, pp, nnodes, world_size):
    """A config that asks for ``slices``, or for none when it is ``None``."""
    return SimpleNamespace(
        additional_config={} if slices is None else {"pp_slices": slices},
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pp, nnodes=nnodes, world_size=world_size
        ),
    )


@pytest.mark.parametrize("slices", [None, 1])
def test_one_slice_has_no_layout(slices):
    assert pp_slices.pipeline_slices(_config(slices, 4, 2, 4)) is None
    assert pp_slices.pipeline_slices(_config(slices, 1, 2, 16)) is None
    assert not pp_slices.slices_requested(_config(slices, 4, 2, 4))
    # Nothing but the setting is read.
    bare = _config(slices, 4, 2, 4)
    bare.parallel_config = SimpleNamespace()
    assert pp_slices.pipeline_slices(bare) is None


def test_the_layout_cuts_stages_hosts_and_ranks_slice_major():
    # Four stages of eight workers on four hosts of eight: two hosts and two
    # stages a slice.
    layout = pp_slices.pipeline_slices(_config(2, 4, 4, 32))
    assert layout == PipelineSlices(ranks=(16, 16), stages=4, nnodes=4)
    assert (
        layout.stages_of(1),
        layout.world_size_of(1),
        layout.hosts_of(1),
        layout.stage_width,
    ) == (2, 16, 2, 8)
    assert [layout.slice_of_rank(r) for r in (0, 15, 16, 31)] == [0, 0, 1, 1]
    assert [layout.slice_of_node(n) for n in range(4)] == [0, 0, 1, 1]
    assert [layout.slice_start(r) for r in (0, 15, 16, 31)] == [0, 0, 16, 16]


@pytest.mark.parametrize(
    ("slices", "pp", "nnodes", "message"),
    [
        (3, 4, 3, r"pp_slices=3 must divide --pipeline-parallel-size \(4\)"),
        (2, 4, 3, r"pp_slices=2 must divide --nnodes \(3\)"),
        (2, 4, 1, r"pp_slices=2 must divide --nnodes \(1\)"),
        # an engine without a pipeline
        (2, 1, 2, r"pp_slices=2 must divide --pipeline-parallel-size \(1\)"),
        (0, 4, 2, r"pp_slices must be at least 1, got 0\."),
        (-1, 4, 2, r"pp_slices must be at least 1, got -1\."),
    ],
)
def test_slices_of_unequal_stages_or_hosts_are_refused(slices, pp, nnodes, message):
    with pytest.raises(ValueError, match=message):
        pp_slices.pipeline_slices(_config(slices, pp, nnodes, pp))


def test_more_hosts_than_workers_is_refused_not_divided_by_zero():
    with pytest.raises(ValueError, match="6 workers do not split evenly"):
        pp_slices.pipeline_slices(_config([4, 2], 6, 8, 6))


def test_the_cut_is_resolved_once_into_the_stages_of_each_slice():
    equal = _config(2, 8, 2, 8)
    listed = _config([4, 4], 8, 2, 8)
    assert pp_slices.resolve_pipeline_slices(
        equal
    ) == pp_slices.resolve_pipeline_slices(listed)
    # Both now read the same, so they key the compile cache alike.
    assert equal.additional_config == listed.additional_config == {"pp_slices": [4, 4]}
    one = _config(1, 8, 2, 8)
    assert pp_slices.resolve_pipeline_slices(one) is None
    assert one.additional_config == {}
    # The slices move a stage's devices within its torch world, and with them
    # the device assignment of its meshes, so they stay in the key.
    from vllm_torchtpu.runner.utils import HASH_IGNORED_ADDITIONAL_CONFIG_KEYS

    assert pp_slices.SLICES_KEY not in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS


@pytest.mark.parametrize(
    ("ranks", "stages", "nnodes", "per_slice", "node_slices"),
    [
        # stages (4, 2) of one device on six hosts of one rank
        ((4, 2), 6, 6, [(4, 4, 0, 0, 0), (2, 2, 4, 4, 4)], [0, 0, 0, 0, 1, 1]),
        # the same stages on three hosts of two ranks
        ((4, 2), 6, 3, [(4, 2, 0, 0, 0), (2, 1, 4, 4, 2)], [0, 0, 1]),
        # stages (2, 1) of four devices, a stage a host
        ((8, 4), 3, 3, [(2, 2, 0, 0, 0), (1, 1, 8, 2, 2)], [0, 0, 1]),
        # the same stages, each spanning two hosts of two ranks
        ((8, 4), 3, 6, [(2, 4, 0, 0, 0), (1, 2, 8, 2, 4)], [0, 0, 0, 0, 1, 1]),
    ],
    ids=["stage_a_host", "two_stages_a_host", "stage_a_host_of_4", "stage_on_2_hosts"],
)
def test_slices_of_different_sizes_follow_from_their_ranks(
    ranks, stages, nnodes, per_slice, node_slices
):
    layout = PipelineSlices(ranks=ranks, stages=stages, nnodes=nnodes)
    # (stages, hosts, first rank, first stage, first node) of each slice
    assert [
        (
            layout.stages_of(s),
            layout.hosts_of(s),
            layout.first_rank_of(s),
            layout.first_stage_of(s),
            layout.first_node_of(s),
        )
        for s in range(layout.slices)
    ] == per_slice
    assert [layout.slice_of_node(n) for n in range(nnodes)] == node_slices
    # The engine ranks of a slice are the ranks on its hosts.
    per_host = layout.devices_per_host
    for rank in range(layout.world_size):
        assert layout.slice_of_rank(rank) == node_slices[rank // per_host]
        assert layout.slice_start(rank) == layout.first_rank_of(
            layout.slice_of_rank(rank)
        )


@pytest.mark.parametrize(
    ("listed", "pp", "nnodes", "world_size", "ranks"),
    [
        ([4, 2], 6, 6, 6, (4, 2)),
        ([4, 2], 6, 3, 6, (4, 2)),
        ([2, 1], 3, 3, 12, (8, 4)),
        ([1, 2, 1], 4, 4, 8, (2, 4, 2)),
    ],
)
def test_a_list_gives_the_stages_of_each_slice(listed, pp, nnodes, world_size, ranks):
    layout = pp_slices.pipeline_slices(_config(listed, pp, nnodes, world_size))
    assert layout == PipelineSlices(ranks=ranks, stages=pp, nnodes=nnodes)


@pytest.mark.parametrize(
    ("number", "listed", "pp", "nnodes", "world_size"),
    [(2, [2, 2], 4, 4, 32), (3, [2, 2, 2], 6, 3, 6), (2, [8, 8], 16, 2, 16)],
)
def test_a_number_and_a_list_of_equal_slices_agree(
    number, listed, pp, nnodes, world_size
):
    assert pp_slices.pipeline_slices(
        _config(number, pp, nnodes, world_size)
    ) == pp_slices.pipeline_slices(_config(listed, pp, nnodes, world_size))


@pytest.mark.parametrize(
    ("slices", "pp", "nnodes", "message"),
    [
        ([4], 6, 6, r"pp_slices=\[4\] lists one slice.*drop pp_slices"),
        ([4, 0], 4, 4, r"pp_slices=\[4, 0\]: every slice holds at least 1 stage"),
        ([4, -1], 3, 3, r"every slice holds at least 1 stage"),
        ([], 6, 6, r"every slice holds at least 1 stage"),
        ([3, 2], 6, 6, r"lists 5 stages.*--pipeline-parallel-size \(6\)"),
        # an engine without a pipeline
        ([1, 1], 1, 2, r"lists 2 stages.*--pipeline-parallel-size \(1\)"),
        # stages of one rank on two hosts of three
        ([4, 2], 6, 2, r"slice 0 holds 4 engine ranks.*every host runs 3 workers"),
        ("4,2", 6, 6, r"pp_slices='4,2' is neither a number"),
        ([4.0, 2], 6, 6, r"is neither a number"),
        (True, 6, 6, r"is neither a number"),
        ({"slices": 2}, 6, 6, r"is neither a number"),
    ],
)
def test_a_cut_that_does_not_fit_the_pipeline_is_refused(slices, pp, nnodes, message):
    with pytest.raises(ValueError, match=message):
        pp_slices.pipeline_slices(_config(slices, pp, nnodes, pp))


class _InSlice(SimpleNamespace):
    """vLLM's pipeline group of a worker: its column over its slice's
    stages, in ranks of the slice's torch world."""

    def destroy(self):
        self.destroyed = True


def _in_slice(layout, engine_rank):
    local = engine_rank - layout.slice_start(engine_rank)
    width = layout.stage_width
    stages = layout.stages_of(layout.slice_of_rank(engine_rank))
    return _InSlice(
        rank_in_group=local // width,
        world_size=stages,
        ranks=[stage * width + local % width for stage in range(stages)],
        destroyed=False,
    )


@pytest.mark.parametrize("width", [1, 8])
@pytest.mark.parametrize("slices", [2, 4])
def test_the_group_reports_the_place_in_the_whole_pipeline(slices, width):
    stages = 8
    layout = PipelineSlices(
        ranks=(stages * width // slices,) * slices, stages=stages, nnodes=slices
    )
    column = width - 1
    # first, middle and last stages of every slice
    for stage in range(stages):
        rank = stage * width + column
        group = pp_slices.SlicedPipelineGroup(
            _in_slice(layout, rank), layout, rank, _store()
        )
        assert group.rank == rank
        assert (group.rank_in_group, group.world_size) == (stage, stages)
        assert group.ranks == [s * width + column for s in range(stages)]
        assert (group.first_rank, group.last_rank) == (
            column,
            (stages - 1) * width + column,
        )
        assert group.is_first_rank == (stage == 0)
        assert group.is_last_rank == (stage == stages - 1)


def test_the_group_reports_the_place_of_a_rank_on_a_smaller_slice():
    # stages (2, 1) of four ranks: engine rank 9 is column 1 of the one stage
    # of slice 1, the last of the pipeline
    layout = PipelineSlices(ranks=(8, 4), stages=3, nnodes=3)
    in_slice = _in_slice(layout, 9)
    assert (in_slice.rank_in_group, in_slice.world_size) == (0, 1)
    group = pp_slices.SlicedPipelineGroup(in_slice, layout, 9, _store())
    assert (group.rank_in_group, group.world_size) == (2, 3)
    assert group.ranks == [1, 5, 9]
    assert group.is_last_rank and not group.is_first_rank


def test_the_group_has_no_collectives_and_destroys_vllms_group():
    layout = PipelineSlices(ranks=(2, 2), stages=4, nnodes=2)
    in_slice = _in_slice(layout, 2)
    group = pp_slices.SlicedPipelineGroup(in_slice, layout, 2, _store())
    for name in (
        "broadcast_object",
        "broadcast_tensor_dict",
        "send_tensor_dict",
        "cpu_group",
        "next_rank",
    ):
        with pytest.raises(AttributeError):
            getattr(group, name)
    group.destroy()
    assert in_slice.destroyed


def test_the_group_keeps_the_hand_offs_keys_under_its_namespace():
    layout = PipelineSlices(ranks=(2, 2), stages=4, nnodes=2)
    store = _store()
    group = pp_slices.SlicedPipelineGroup(
        _in_slice(layout, 2), layout, 2, store, namespace="engine1"
    )
    group.store.set("key", "value")
    assert store.get("engine1/key") == b"value"
    assert group.timeout == pp_slices.default_pg_timeout


def test_a_group_of_another_stage_count_is_refused():
    layout = PipelineSlices(ranks=(4, 2), stages=6, nnodes=3)
    wrong = _in_slice(layout, 0)
    wrong.world_size = 2
    with pytest.raises(RuntimeError, match="group of 2 stages .* slice 0 .* holds 4"):
        pp_slices.SlicedPipelineGroup(wrong, layout, 0, _store())


@pytest.mark.parametrize(
    ("call", "value", "bound"),
    [
        ("slice_of_rank", -1, 5),
        ("slice_of_rank", 6, 5),
        ("slice_of_node", -1, 2),
        ("slice_of_node", 3, 2),
        ("first_rank_of", -1, 1),
        ("first_rank_of", 2, 1),
        ("stages_of", 2, 1),
        ("world_size_of", -1, 1),
    ],
)
def test_an_index_outside_the_layout_is_refused(call, value, bound):
    layout = PipelineSlices(ranks=(4, 2), stages=6, nnodes=3)
    with pytest.raises(ValueError, match=f"{value} is outside 0 to {bound}"):
        getattr(layout, call)(value)


@pytest.mark.parametrize(
    ("ranks", "stages", "nnodes"),
    [
        ((), 4, 2),
        ((4, 0), 4, 2),
        ((2, 2), 0, 2),
        ((2, 2), 4, 0),
        # four ranks in three stages, or on three hosts
        ((2, 2), 3, 2),
        ((2, 2), 4, 3),
        # stages of four ranks on hosts of two: a one-host slice splits one
        ((2, 6), 2, 4),
        # hosts of two ranks: a slice of one rank splits one
        ((3, 1), 4, 2),
    ],
    ids=[
        "no_slices",
        "no_ranks",
        "no_stages",
        "no_hosts",
        "stage_width",
        "host_width",
        "whole_stages",
        "whole_hosts",
    ],
)
def test_a_layout_of_partial_stages_or_hosts_is_refused(ranks, stages, nnodes):
    with pytest.raises(ValueError, match="is not a pipeline cut into slices"):
        PipelineSlices(ranks=ranks, stages=stages, nnodes=nnodes)


def test_a_stage_beyond_the_slice_is_refused():
    layout = PipelineSlices(ranks=(2, 2), stages=4, nnodes=2)
    wrong = _in_slice(layout, 3)
    wrong.rank_in_group = 5
    with pytest.raises(RuntimeError, match="engine rank 3 is stage 5 of slice 1"):
        pp_slices.SlicedPipelineGroup(wrong, layout, 3, _store())


def test_a_stage_that_disagrees_with_the_engine_ranks_is_refused():
    layout = PipelineSlices(ranks=(2, 2), stages=4, nnodes=2)
    wrong = _in_slice(layout, 3)
    wrong.rank_in_group = 0
    with pytest.raises(RuntimeError, match="engine rank 3 is stage 0 of slice 1"):
        pp_slices.SlicedPipelineGroup(wrong, layout, 3, _store())


def test_code_inside_the_torch_world_keeps_the_slice_pipeline(monkeypatch):
    layout = PipelineSlices(ranks=(4, 4), stages=4, nnodes=2)
    in_slice = _in_slice(layout, 7)
    monkeypatch.setattr(parallel_state, "_PP", in_slice)
    # Without the stand-in, vLLM's group is the pipeline inside the world.
    assert pp_slices.in_slice_pipeline_group() is in_slice
    store = _store()
    timeout = timedelta(seconds=7)
    group = pp_slices.install_sliced_pipeline_group(layout, 7, store, timeout=timeout)
    assert parallel_state.get_pp_group() is group and group.timeout == timeout
    assert (group.rank_in_group, group.world_size) == (3, 4)
    assert pp_slices.in_slice_pipeline_group() is in_slice
    # A second install would wrap the stand-in itself.
    with pytest.raises(RuntimeError, match="already has a sliced pipeline group"):
        pp_slices.install_sliced_pipeline_group(layout, 7, store)
    # the meshes of PCP and EP are built inside the slice's torch world
    assert mesh_utils.get_pipeline_stage() == (1, 2)


@pytest.mark.parametrize(
    ("node_rank", "nnodes", "master_addr"),
    [(3, 4, "10.0.0.3"), (1, 2, "10.0.0.1")],
    ids=["two_hosts_a_slice", "one_host_a_slice"],
)
def test_the_slice_view_describes_the_slice_alone(node_rank, nnodes, master_addr):
    """PP16 of one device a stage over two slices."""
    parallel_config = ParallelConfig(
        pipeline_parallel_size=16,
        nnodes=nnodes,
        node_rank=node_rank,
        master_addr="10.0.0.1",
        distributed_executor_backend="mp",
    )
    vllm_config = SimpleNamespace(
        parallel_config=parallel_config, model_config=object()
    )
    layout = PipelineSlices(ranks=(8, 8), stages=16, nnodes=nnodes)
    view = pp_slices.slice_view(vllm_config, layout, "10.0.0.3")
    sliced = view.parallel_config
    assert (
        sliced is not parallel_config and view.model_config is vllm_config.model_config
    )
    assert (sliced.pipeline_parallel_size, sliced.world_size) == (8, 8)
    assert (sliced.nnodes, sliced.node_rank) == (nnodes // 2, node_rank % (nnodes // 2))
    # vLLM derives the torch world from these when the slice spans hosts.
    assert sliced.master_addr == master_addr
    assert sliced.world_size_across_dp == 8
    assert sliced.local_world_size == parallel_config.local_world_size
    # the engine's own config is untouched
    assert (parallel_config.pipeline_parallel_size, parallel_config.world_size) == (
        16,
        16,
    )
    assert (parallel_config.nnodes, parallel_config.node_rank) == (nnodes, node_rank)


@pytest.mark.parametrize(
    ("node_rank", "view"),
    [(1, (4, 4, 2, 1, "10.0.0.2")), (2, (2, 2, 1, 0, "10.0.0.1"))],
    ids=["two_hosts_a_slice", "one_host_a_slice"],
)
def test_the_slice_view_of_slices_of_different_sizes(node_rank, view):
    """PP6 of one device a stage on three hosts of two, as stages (4, 2):
    slice 0 on hosts 0 and 1, slice 1 on host 2."""
    parallel_config = ParallelConfig(
        pipeline_parallel_size=6,
        nnodes=3,
        node_rank=node_rank,
        master_addr="10.0.0.1",
        distributed_executor_backend="mp",
    )
    vllm_config = SimpleNamespace(parallel_config=parallel_config)
    layout = PipelineSlices(ranks=(4, 2), stages=6, nnodes=3)
    sliced = pp_slices.slice_view(vllm_config, layout, "10.0.0.2").parallel_config
    assert (
        sliced.pipeline_parallel_size,
        sliced.world_size,
        sliced.nnodes,
        sliced.node_rank,
        sliced.master_addr,
    ) == view
    assert sliced.local_world_size == parallel_config.local_world_size == 2


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"pipeline_parallel_size": 4}, "the engine has 4 stages, 4 workers"),
        ({"nnodes": 2, "node_rank": 1}, "6 workers and 2 hosts"),
        ({"data_parallel_size": 2}, "one data-parallel engine"),
    ],
    ids=["stages", "hosts", "data_parallel"],
)
def test_a_slice_view_of_a_config_the_layout_does_not_cut_is_refused(change, message):
    settings = dict(
        pipeline_parallel_size=6,
        nnodes=3,
        node_rank=1,
        master_addr="10.0.0.1",
        distributed_executor_backend="mp",
    )
    settings.update(change)
    if change.get("data_parallel_size", 1) > 1:
        parallel_config = SimpleNamespace(**settings, world_size=6)
    else:
        parallel_config = ParallelConfig(**settings)
    layout = PipelineSlices(ranks=(4, 2), stages=6, nnodes=3)
    with pytest.raises(ValueError, match=message):
        pp_slices.slice_view(
            SimpleNamespace(parallel_config=parallel_config), layout, "10.0.0.2"
        )


def test_a_slice_view_of_a_slice_of_several_hosts_needs_its_first_host():
    parallel_config = ParallelConfig(
        pipeline_parallel_size=6,
        nnodes=3,
        node_rank=1,
        master_addr="10.0.0.1",
        distributed_executor_backend="mp",
    )
    layout = PipelineSlices(ranks=(4, 2), stages=6, nnodes=3)
    with pytest.raises(ValueError, match="slice 0 of .* needs its first host"):
        pp_slices.slice_view(
            SimpleNamespace(parallel_config=parallel_config), layout, None
        )


class _Queue:
    """MessageQueue, recording how each was made; a handle names its queue."""

    made = []

    def __init__(self, n_reader, n_local_reader, max_chunk_bytes, max_chunks):
        self.handle = ("reply", len(_Queue.made), n_local_reader)
        self.ready = False
        _Queue.made.append(self)

    @staticmethod
    def create_from_handle(handle, rank):
        queue = _Queue.__new__(_Queue)
        queue.handle = handle
        queue.reader_rank = rank
        queue.ready = False
        return queue

    def export_handle(self):
        return self.handle

    def wait_until_ready(self):
        self.ready = True


@pytest.fixture
def queues(monkeypatch):
    _Queue.made = []
    monkeypatch.setattr(shm_broadcast, "MessageQueue", _Queue)
    return _Queue


def _on_every_rank(world_size, call):
    """Runs ``call(rank)`` for every engine rank at once, as the workers do;
    returns the results in rank order."""
    results, errors = [None] * world_size, []

    def run(rank):
        try:
            results[rank] = call(rank)
        except BaseException as exc:  # reported by the test thread
            errors.append(exc)

    threads = [
        threading.Thread(target=run, args=(rank,), daemon=True)
        for rank in range(world_size)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(TIMEOUT)
        assert not thread.is_alive(), "a worker never finished"
    assert not errors, errors
    return results


def _engine(store, rank, world, local_world_size, **kwargs):
    kwargs.setdefault("timeout", timedelta(seconds=TIMEOUT))
    return pp_slices.EngineQueues(store, rank, world, local_world_size, **kwargs)


@pytest.mark.parametrize("blocking", [False, True])
def test_every_worker_joins_the_engines_broadcast_queue(queues, blocking):
    store = _store()
    handle = ("broadcast", "from the executor")
    world = 4

    def join(rank):
        engine = _engine(store, rank, world, 2)
        # Only the workers of node 0 get the executor's handle.
        own = handle if rank < 2 else None
        return engine.create_mq_broadcaster(
            external_writer_handle=own, blocking=blocking
        )

    joined = _on_every_rank(world, join)
    assert [(q.handle, q.reader_rank) for q in joined] == [
        (handle, rank) for rank in range(world)
    ]
    assert all(q.ready == blocking for q in joined)


def test_the_writer_rank_needs_the_executors_handle(queues):
    engine = _engine(_store(), 0, 2, 1)
    with pytest.raises(NotImplementedError, match="needs the queue's handle"):
        engine.create_mq_broadcaster(external_writer_handle=None)


def test_the_reader_gets_every_reply_queue_in_rank_order(queues):
    store = _store()
    world = 6

    def reply(rank):
        engine = _engine(store, rank, world, 2)
        return engine.create_single_reader_mq_broadcasters(reader_rank_in_group=0)

    replies = _on_every_rank(world, reply)
    handles = {rank: queue.export_handle() for rank, (queue, _) in enumerate(replies)}
    assert replies[0][1] == [handles[rank] for rank in range(world)]
    assert all(others == [] for _, others in replies[1:])
    # The queue is read through shared memory on the reader's host only:
    # ranks 0 and 1 are on node 0.
    assert [handles[rank][2] for rank in range(world)] == [1, 1, 0, 0, 0, 0]
    assert not any(queue.ready for queue, _ in replies)


def test_engine_queues_take_the_place_of_the_inner_world_group(monkeypatch):
    monkeypatch.setattr(parallel_state, "_INNER_DP_WORLD", None)
    store = _store()
    timeout = timedelta(seconds=9)
    queues = pp_slices.install_engine_queues(store, 3, 8, 4, timeout=timeout)
    assert parallel_state._INNER_DP_WORLD is queues
    assert (queues.store, queues.rank) == (store, 3)
    assert (queues.world_size, queues.local_world_size) == (8, 4)
    # The store's waits end after the engine's CPU collective timeout.
    assert store.timeout == timeout


@pytest.mark.parametrize(
    ("rank", "world", "local", "message"),
    [
        (-1, 4, 2, "engine rank -1 of 4 workers"),
        (4, 4, 2, "engine rank 4 of 4 workers"),
        (0, 4, 0, "0 a host"),
        (0, 6, 4, "4 a host"),
    ],
    ids=["negative_rank", "rank_past_the_engine", "no_workers_a_host", "partial_host"],
)
def test_engine_queues_of_a_worker_outside_whole_hosts_are_refused(
    rank, world, local, message
):
    with pytest.raises(ValueError, match=message):
        _engine(_store(), rank, world, local)


def test_a_writer_or_reader_outside_the_engine_is_refused(queues):
    engine = _engine(_store(), 0, 2, 1)
    with pytest.raises(ValueError, match="writer rank 2 is not one of the engine"):
        engine.create_mq_broadcaster(writer_rank=2, external_writer_handle="h")
    with pytest.raises(ValueError, match="reader rank -1 is not one of the engine"):
        engine.create_single_reader_mq_broadcasters(reader_rank_in_group=-1)


@pytest.mark.parametrize(
    ("world", "replying", "missing"),
    [(3, [1], "[2]"), (4, [2, 3], "[1]"), (4, [2], "[1, 3]")],
    ids=["last", "first_of_several", "two"],
)
def test_a_reply_queue_that_never_comes_names_the_ranks_missing(
    queues, world, replying, missing
):
    store = _store()
    for rank in replying:
        _engine(store, rank, world, world).create_single_reader_mq_broadcasters()
    reader = _engine(store, 0, world, world, timeout=timedelta(seconds=0.5))
    with pytest.raises(RuntimeError) as raised:
        reader.create_single_reader_mq_broadcasters()
    assert f"handles of engine ranks {missing}, which have not" in str(raised.value)


def test_engines_in_other_namespaces_share_a_store_without_meeting(queues):
    store = _store()
    writers = [_engine(store, 0, 2, 2, namespace=f"engine{e}") for e in (0, 1)]
    readers = [_engine(store, 1, 2, 2, namespace=f"engine{e}") for e in (0, 1)]
    # Both writers publish before either reader reads, so a key the engines
    # shared would give engine 0's reader engine 1's handle.
    for engine, writer in enumerate(writers):
        writer.create_mq_broadcaster(
            external_writer_handle=("broadcast", engine), blocking=False
        )
    assert [reader.create_mq_broadcaster().handle for reader in readers] == [
        ("broadcast", 0),
        ("broadcast", 1),
    ]


def test_every_worker_meets_at_the_engines_barrier():
    store = _store()
    world = 4
    lock = threading.Lock()
    events: list[tuple[int, str, int]] = []
    entered: dict[int, set[int]] = {0: set(), 1: set()}
    first_ready = threading.Event()
    second_ready = threading.Event()

    def record(step: int, phase: str, rank: int) -> None:
        with lock:
            events.append((step, phase, rank))
            if phase == "enter":
                entered[step].add(rank)
                if step == 0 and len(entered[0]) == world - 1:
                    first_ready.set()
                elif step == 1 and len(entered[1]) == world - 1:
                    second_ready.set()

    def meet(rank):
        engine = _engine(store, rank, world, 2)
        if rank == 0:
            assert first_ready.wait(TIMEOUT)
        record(0, "enter", rank)
        engine.barrier()
        record(0, "exit", rank)

        if rank == 1:
            assert second_ready.wait(TIMEOUT)
        record(1, "enter", rank)
        engine.barrier()
        record(1, "exit", rank)
        return rank

    assert _on_every_rank(world, meet) == list(range(world))
    for step in (0, 1):
        enter_indices = [
            i
            for i, (s, phase, _) in enumerate(events)
            if s == step and phase == "enter"
        ]
        exit_indices = [
            i for i, (s, phase, _) in enumerate(events) if s == step and phase == "exit"
        ]
        assert len(enter_indices) == world
        assert len(exit_indices) == world
        assert max(enter_indices) < min(exit_indices)


def test_engine_barrier_times_out_when_a_rank_is_missing():
    engine = _engine(_store(), 0, 2, 1, timeout=timedelta(seconds=0.5))
    with pytest.raises((RuntimeError, TimeoutError)):
        engine.barrier()


def test_engine_barrier_times_out_once_with_two_missing_ranks(monkeypatch):
    timeout = timedelta(seconds=0.1)
    real_prefix_store = pp_slices.PrefixStore
    wait_calls: list[tuple[list[str], timedelta | None]] = []
    get_calls: list[str] = []

    class _RecordingPrefixStore:
        def __init__(self, prefix, base):
            self._inner = real_prefix_store(prefix, base)

        def set(self, key, value):
            return self._inner.set(key, value)

        def get(self, key):
            get_calls.append(key)
            return self._inner.get(key)

        def wait(self, keys, wait_timeout=None):
            wait_calls.append((list(keys), wait_timeout))
            if wait_timeout is None:
                return self._inner.wait(keys)
            return self._inner.wait(keys, wait_timeout)

    monkeypatch.setattr(pp_slices, "PrefixStore", _RecordingPrefixStore)
    engine = _engine(_store(), 0, 3, 1, timeout=timeout)
    with pytest.raises((RuntimeError, TimeoutError)):
        engine.barrier()
    assert wait_calls == [(["0", "1", "2"], timeout)]
    assert get_calls == []


def _parameters(function):
    return [
        (p.name, p.kind, p.default)
        for p in inspect.signature(function).parameters.values()
    ]


@pytest.mark.parametrize(
    "name", ["create_mq_broadcaster", "create_single_reader_mq_broadcasters"]
)
def test_the_queue_calls_take_the_arguments_of_vllms_group(name):
    assert _parameters(getattr(pp_slices.EngineQueues, name)) == _parameters(
        getattr(GroupCoordinator, name)
    )


def test_the_pipeline_group_has_what_readers_of_vllms_group_use():
    source = inspect.getsource(GroupCoordinator.__init__)
    for name in ("rank", "ranks", "world_size", "rank_in_group"):
        assert f"self.{name} =" in source
    for name in ("first_rank", "last_rank", "is_first_rank", "is_last_rank", "destroy"):
        assert hasattr(GroupCoordinator, name)
        assert hasattr(pp_slices.SlicedPipelineGroup, name)


@contextlib.contextmanager
def _shut_down(made):
    try:
        yield made
    finally:
        for queue in made:
            with contextlib.suppress(Exception):
                queue.shutdown()


@pytest.fixture
def small_queues(monkeypatch):
    """Shared-memory queues small enough for a test pod's /dev/shm."""
    monkeypatch.setattr(pp_slices, "REPLY_CHUNK_BYTES", 1 << 16)
    monkeypatch.setattr(pp_slices, "REPLY_CHUNKS", 2)
    return {"max_chunk_bytes": 1 << 16, "max_chunks": 2}


def test_real_queue_handles_pass_through_both_calls(small_queues):
    from vllm.distributed.device_communicators.shm_broadcast import Handle, MessageQueue

    store = _store()
    with _shut_down([]) as made:
        # The executor's queue, which the two workers of one host read.
        writer = MessageQueue(n_reader=2, n_local_reader=2, **small_queues)
        made.append(writer)

        def join(rank):
            engine = _engine(store, rank, 2, 2)
            broadcast = engine.create_mq_broadcaster(
                external_writer_handle=writer.export_handle() if rank == 0 else None,
                blocking=False,
            )
            reply, handles = engine.create_single_reader_mq_broadcasters()
            made.extend((broadcast, reply))
            return broadcast, reply, handles

        joined = _on_every_rank(2, join)
        assert all(isinstance(broadcast, MessageQueue) for broadcast, _, _ in joined)
        replies = [reply.export_handle() for _, reply, _ in joined]
        assert all(isinstance(handle, Handle) for handle in joined[0][2])
        assert joined[0][2] == replies and joined[1][2] == []


def test_vllms_worker_joins_its_queues_through_the_stand_in(monkeypatch, small_queues):
    from vllm.distributed.device_communicators.shm_broadcast import MessageQueue
    from vllm.v1.executor.multiproc_executor import WorkerProc

    monkeypatch.setattr(parallel_state, "_INNER_DP_WORLD", None)
    pp_slices.install_engine_queues(_store(), 0, 1, 1)
    with _shut_down([]) as made:
        writer = MessageQueue(n_reader=1, n_local_reader=1, **small_queues)
        made.append(writer)
        worker = SimpleNamespace()
        config = SimpleNamespace(parallel_config=SimpleNamespace(nnodes_within_dp=2))
        WorkerProc._init_message_queues(worker, writer.export_handle(), config)
        made.extend((worker.rpc_broadcast_mq, worker.worker_response_mq))
        assert isinstance(worker.rpc_broadcast_mq, MessageQueue)
        assert worker.peer_response_handles == [
            worker.worker_response_mq.export_handle()
        ]


@pytest.mark.parametrize(
    ("stages", "engine_rank", "node_rank", "rank", "view"),
    [
        ([4, 2], 3, 1, 3, (4, 4, 2, 1, "10.0.0.1")),
        ([2, 4], 5, 2, 3, (4, 4, 2, 1, "10.0.0.2")),
        ([4, 2], 5, 2, 1, (2, 2, 1, 0, "10.0.0.9")),
    ],
    ids=["first_slice", "later_slice", "one_host_slice"],
)
def test_a_worker_brings_up_its_slices_world_and_the_stand_ins(
    monkeypatch, stages, engine_rank, node_rank, rank, view
):
    """PP6 of one device a stage on three hosts of two. As stages [4, 2],
    engine rank 3 is on host 1, rank 3 of slice 0, which hosts 0 and 1 make;
    as [2, 4], engine rank 5 is on host 2, rank 3 of slice 1, which hosts 1
    and 2 make. A slice meets at the address its first host published. As
    [4, 2], engine rank 5 is on host 2, rank 1 of slice 1, which host 2
    makes alone and which keeps the engine's address."""
    from vllm.config import get_current_vllm_config

    store = _store()
    for host in range(3):
        store.set(f"tpu_mp_nnodes_ip_{host}", f"10.0.0.{host + 1}")
    parallel_config = ParallelConfig(
        pipeline_parallel_size=6,
        nnodes=3,
        node_rank=node_rank,
        master_addr="10.0.0.9",
        distributed_executor_backend="mp",
        cpu_distributed_timeout_seconds=600,
    )
    vllm_config = SimpleNamespace(
        parallel_config=parallel_config, additional_config={"pp_slices": stages}
    )
    layout = pp_slices.pipeline_slices(vllm_config)
    seen = {}

    def init_distributed_environment(**kwargs):
        view = get_current_vllm_config().parallel_config
        seen["init"] = kwargs
        seen["view"] = (
            view.pipeline_parallel_size,
            view.world_size,
            view.nnodes,
            view.node_rank,
            view.master_addr,
        )

    def init_model_parallel(stages):
        seen["stages"] = stages
        # vLLM's pipeline group over the slice's stages.
        monkeypatch.setattr(parallel_state, "_PP", _in_slice(layout, engine_rank))

    monkeypatch.setattr(parallel_state, "_INNER_DP_WORLD", None)
    pp_slices.init_slice(
        vllm_config,
        layout,
        engine_rank,
        store,
        local_rank=1,
        distributed_init_method="env://",
        backend="gloo",
        init_distributed_environment=init_distributed_environment,
        init_model_parallel=init_model_parallel,
    )
    assert seen["init"] == {
        "world_size": view[1],
        "rank": rank,
        "local_rank": 1,
        "distributed_init_method": "env://",
        "backend": "gloo",
    }
    assert seen["view"] == view
    assert seen["stages"] == view[0]
    timeout = timedelta(seconds=600)
    group = parallel_state.get_pp_group()
    assert isinstance(group, pp_slices.SlicedPipelineGroup)
    assert (group.rank_in_group, group.world_size, group.timeout) == (
        engine_rank,
        6,
        timeout,
    )
    queues = parallel_state._INNER_DP_WORLD
    assert isinstance(queues, pp_slices.EngineQueues)
    assert (queues.rank, queues.world_size, queues.local_world_size) == (
        engine_rank,
        6,
        2,
    )
    assert store.timeout == timeout
