# SPDX-License-Identifier: Apache-2.0
"""Resource ordering for split-SparseCore MoE communication."""

import gc
import json
import threading

import pytest

from vllm_torchtpu.compilation import moe_schedule
from vllm_torchtpu.compilation.moe_schedule import Module, rewrite_moe_schedule


@pytest.fixture
def gc_enabled():
    was_enabled = gc.isenabled()
    gc.enable()
    yield
    if was_enabled:
        gc.enable()
    else:
        gc.disable()


@pytest.mark.cpu_test
def test_compile_thread_rewrite_runs_without_automatic_gc(gc_enabled, monkeypatch):
    seen = []
    monkeypatch.setattr(
        moe_schedule, "rewrite_moe_schedule", lambda blob: seen.append(gc.isenabled())
    )
    moe_schedule.rewrite_moe_schedule_without_gc(b"")
    assert seen == [False]
    assert gc.isenabled()

    gc.disable()
    moe_schedule.rewrite_moe_schedule_without_gc(b"")
    assert not gc.isenabled()


@pytest.mark.cpu_test
def test_compile_thread_rewrite_restores_gc_on_error(gc_enabled, monkeypatch):
    def fail(blob):
        raise ValueError("bad module")

    monkeypatch.setattr(moe_schedule, "rewrite_moe_schedule", fail)
    with pytest.raises(ValueError):
        moe_schedule.rewrite_moe_schedule_without_gc(b"")
    assert gc.isenabled()


@pytest.mark.cpu_test
def test_overlapping_compile_threads_keep_gc_off_until_last_exits(
    gc_enabled, monkeypatch
):
    entered = threading.Barrier(2)
    first_done = threading.Event()
    states = {}

    def rewrite(blob):
        entered.wait()
        if blob == b"second":
            assert first_done.wait(timeout=10)
            # The first thread has left the wrapper; GC must stay deferred.
            states["after_first_exit"] = gc.isenabled()

    def first():
        moe_schedule.rewrite_moe_schedule_without_gc(b"first")
        first_done.set()

    monkeypatch.setattr(moe_schedule, "rewrite_moe_schedule", rewrite)
    threads = [
        threading.Thread(target=first),
        threading.Thread(
            target=moe_schedule.rewrite_moe_schedule_without_gc, args=(b"second",)
        ),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert states == {"after_first_exit": False}
    assert gc.isenabled()


@pytest.mark.cpu_test
@pytest.mark.parametrize("gather_first", [False, True])
def test_independent_multicore_gather_finishes_before_split_moe(gather_first):
    module = Module(entry_computation_id=1)
    comp = module.computations.add(id=1)

    def node(id, opcode, operands=(), marker="", cores=()):
        instruction = comp.instructions.add(id=id, name=str(id), opcode=opcode)
        instruction.operand_ids.extend(operands)
        instruction.metadata.op_name = marker
        if cores:
            instruction.backend_config = json.dumps(
                {"sparse_core_config": {"core_ids": list(cores)}}
            ).encode()

    def gather():
        node(10, "async-start", [1], "read_cache_values/gather", ("0", "1"))
        node(11, "async-done", [10])

    node(1, "parameter")
    if gather_first:
        gather()
    node(2, "async-start", [1], "topology_three_phase_ag", ("1",))
    node(3, "async-done", [2])
    node(4, "custom-call", [1], "moe_early_ag_route")
    node(5, "async-start", [4], "all_gather", ("0",))
    node(6, "async-done", [5], "all_gather")
    node(7, "async-start", [6], "moe_preprocess_sc_scatter", ("0",))
    node(8, "async-done", [7])
    operands = [1] * 17
    operands[10], operands[11] = 8, 3
    node(9, "custom-call", operands, "fused_ep_moe_v2_fp4w_test")
    if not gather_first:
        gather()
    node(12, "async-start", [9], "next_layer/gather", ("0", "1"))
    node(13, "async-done", [12])
    node(14, "tuple", [9, 11, 13])
    comp.root_id = 14

    rewritten = rewrite_moe_schedule(module.SerializeToString())
    assert rewritten is not None
    instructions = Module.FromString(rewritten).computations[0].instructions
    by_id = {n.id: n for n in instructions}
    assert 11 in by_id[2].control_predecessor_ids
    assert 13 not in by_id[2].control_predecessor_ids
    assert json.loads(by_id[2].backend_config)["sparse_core_config"]["core_ids"] == [
        "1"
    ]
    assert json.loads(by_id[5].backend_config)["sparse_core_config"]["core_ids"] == [
        "0"
    ]
    positions = {n.id: i for i, n in enumerate(instructions)}
    for n in instructions:
        for dependency in (*n.operand_ids, *n.control_predecessor_ids):
            assert positions[dependency] < positions[n.id]


@pytest.mark.cpu_test
def test_metadata_independent_work_fills_the_metadata_wait():
    module = Module(entry_computation_id=1)
    comp = module.computations.add(id=1)

    def node(id, opcode, operands=(), marker="", cores=()):
        instruction = comp.instructions.add(id=id, name=str(id), opcode=opcode)
        instruction.operand_ids.extend(operands)
        instruction.metadata.op_name = marker
        if cores:
            instruction.backend_config = json.dumps(
                {"sparse_core_config": {"core_ids": list(cores)}}
            ).encode()

    node(1, "parameter")
    node(20, "custom-call", [1] * 17, "fused_ep_moe_v2_fp4w_previous")
    node(21, "fusion", [20], "hidden")
    node(2, "async-start", [21], "topology_three_phase_ag", ("1",))
    node(3, "async-done", [2])
    node(4, "custom-call", [21], "moe_early_ag_route")
    node(5, "async-start", [4], "all_gather", ("0",))
    node(6, "async-done", [5], "all_gather")
    node(7, "async-start", [6], "moe_preprocess_sc_scatter", ("0",))
    node(8, "async-done", [7])
    # Shared expert gate/up and its quantization never read the metadata.
    node(30, "fusion", [21], "shared_gate_up")
    node(31, "fusion", [30], "shared_quant")
    node(32, "fusion", [6], "plan_after_metadata")
    # Inputs of an unrelated submission, and work after its completion.
    node(34, "fusion", [21], "swa_pages")
    node(35, "async-start", [34], "write_swa_owned_pages", ("0",))
    node(36, "async-done", [35])
    node(37, "fusion", [36], "after_swa_write")
    node(40, "fusion", [1], "position_only")
    operands = [1] * 17
    operands[10], operands[11] = 8, 3
    node(9, "custom-call", operands, "fused_ep_moe_v2_fp4w_test")
    node(33, "fusion", [31, 9], "shared_down")
    node(14, "tuple", [33, 32, 37, 40])
    comp.root_id = 14

    rewritten = rewrite_moe_schedule(module.SerializeToString())
    assert rewritten is not None
    instructions = Module.FromString(rewritten).computations[0].instructions
    by_id = {n.id: n for n in instructions}
    for filler in (30, 31):
        assert 5 in by_id[filler].control_predecessor_ids
        assert filler in by_id[6].control_predecessor_ids
    for kept in (4, 21, 32, 33, 34, 37, 40):
        assert 5 not in by_id[kept].control_predecessor_ids
        assert kept not in by_id[6].control_predecessor_ids
    positions = {n.id: i for i, n in enumerate(instructions)}
    assert positions[5] < positions[30] < positions[31] < positions[6]
    for n in instructions:
        for dependency in (*n.operand_ids, *n.control_predecessor_ids):
            assert positions[dependency] < positions[n.id]


@pytest.mark.cpu_test
def test_native_plan_kernel_submits_activation_before_routing():
    module = Module(entry_computation_id=1)
    comp = module.computations.add(id=1)

    def node(id, opcode, operands=(), marker="", cores=()):
        instruction = comp.instructions.add(id=id, name=str(id), opcode=opcode)
        instruction.operand_ids.extend(operands)
        instruction.metadata.op_name = marker
        if cores:
            instruction.backend_config = json.dumps(
                {"sparse_core_config": {"core_ids": list(cores)}}
            ).encode()

    node(1, "parameter")
    node(20, "custom-call", [1] * 10, "fused_ep_moe_v2_fp4w_previous")
    node(21, "fusion", [20], "hidden")
    # The gate weight's prefetch keeps its own place.
    node(22, "copy-start", [1])
    node(23, "copy-done", [22])
    # Routing, in program order before the activation rows are quantized.
    node(4, "fusion", [21, 23], "gate")
    node(41, "custom-call", [4], "pallas_call")
    node(42, "concatenate", [41], "pack")
    node(5, "async-start", [42], "all_gather", ("1",))
    node(6, "async-done", [5], "all_gather")
    node(40, "fusion", [21], "rowquant")
    node(2, "async-start", [40], "all_gather", ("1",))
    node(3, "async-done", [2], "all_gather")
    node(7, "custom-call", [6], "moe_routing_plan/pallas_call")
    node(8, "get-tuple-element", [7])
    operands = [8, 8, 1, 8, 3, 8, 1, 1, 1, 1]
    node(9, "custom-call", operands, "fused_ep_moe_v2_fp4w_test")
    node(14, "tuple", [9])
    comp.root_id = 14

    rewritten = rewrite_moe_schedule(module.SerializeToString())
    assert rewritten is not None
    instructions = Module.FromString(rewritten).computations[0].instructions
    by_id = {n.id: n for n in instructions}

    def cores(id):
        return json.loads(by_id[id].backend_config)["sparse_core_config"]["core_ids"]

    assert cores(2) == ["0"] and cores(5) == ["1"]
    # Only the routing chain's first op waits on the activation submission.
    assert 2 in by_id[4].control_predecessor_ids
    for kept in (21, 22, 23, 40, 41, 42):
        assert 2 not in by_id[kept].control_predecessor_ids
    positions = {n.id: i for i, n in enumerate(instructions)}
    assert positions[2] < positions[4] < positions[5]
    for n in instructions:
        for dependency in (*n.operand_ids, *n.control_predecessor_ids):
            assert positions[dependency] < positions[n.id]


@pytest.mark.cpu_test
def test_ragged_gather_follows_the_payload_and_completes_after_the_plan():
    module = Module(entry_computation_id=1)
    comp = module.computations.add(id=1)

    def node(id, opcode, operands=(), marker="", cores=()):
        instruction = comp.instructions.add(id=id, name=str(id), opcode=opcode)
        instruction.operand_ids.extend(operands)
        instruction.metadata.op_name = marker
        if cores:
            instruction.backend_config = json.dumps(
                {"sparse_core_config": {"core_ids": list(cores)}}
            ).encode()

    node(1, "parameter")
    node(4, "fusion", [1], "gate")
    node(50, "fusion", [4], "row_count")
    node(40, "fusion", [1], "rowquant")
    # In program order the rows come first; the payload must go before them.
    node(2, "async-start", [40, 50], "moe_ragged_activation_ag/compute_on", ("1",))
    node(3, "async-done", [2])
    node(5, "async-start", [4], "all_gather", ("1",))
    node(6, "async-done", [5], "all_gather")
    node(60, "fusion", [3, 40], "own_rows")
    # The routing plan reads the payload; its scatter feeds the kernel.
    node(32, "fusion", [6], "plan")
    node(7, "async-start", [32], "scatter-add", ("0",))
    node(8, "async-done", [7])
    operands = [1] * 17
    operands[0], operands[10], operands[11] = 32, 8, 60
    node(9, "custom-call", operands, "fused_ep_moe_v2_fp4w_test")
    node(14, "tuple", [9])
    comp.root_id = 14

    rewritten = rewrite_moe_schedule(module.SerializeToString())
    assert rewritten is not None
    instructions = Module.FromString(rewritten).computations[0].instructions
    by_id = {n.id: n for n in instructions}
    assert json.loads(by_id[5].backend_config)["sparse_core_config"]["core_ids"] == [
        "0"
    ]
    assert 5 in by_id[2].control_predecessor_ids
    # Everything else the kernel reads from the payload completes first.
    assert {8, 32} <= set(by_id[3].control_predecessor_ids)
    for kept in (4, 50, 40, 32, 7):
        assert 2 not in by_id[kept].control_predecessor_ids
    positions = {n.id: i for i, n in enumerate(instructions)}
    assert positions[5] < positions[2] < positions[3]
    assert positions[8] < positions[3] < positions[60]
    for n in instructions:
        for dependency in (*n.operand_ids, *n.control_predecessor_ids):
            assert positions[dependency] < positions[n.id]


@pytest.mark.cpu_test
def test_ragged_gather_of_a_packed_plan_layer_is_ordered_the_same_way():
    module = Module(entry_computation_id=1)
    comp = module.computations.add(id=1)

    def node(id, opcode, operands=(), marker="", cores=()):
        instruction = comp.instructions.add(id=id, name=str(id), opcode=opcode)
        instruction.operand_ids.extend(operands)
        instruction.metadata.op_name = marker
        if cores:
            instruction.backend_config = json.dumps(
                {"sparse_core_config": {"core_ids": list(cores)}}
            ).encode()

    node(1, "parameter")
    node(4, "fusion", [1], "gate")
    node(50, "fusion", [4], "row_count")
    node(40, "fusion", [1], "rowquant")
    node(2, "async-start", [40, 50], "moe_ragged_activation_ag/compute_on", ("1",))
    node(3, "async-done", [2])
    node(5, "async-start", [4], "all_gather", ("1",))
    node(6, "async-done", [5], "all_gather")
    node(60, "fusion", [3, 40], "own_rows")
    # The chunked routing plan kernel reads the payload; its slab row feeds
    # the token gather's scatter, its packed table the kernel.
    node(32, "custom-call", [6], "moe_routing_plan_chunked/pallas_call")
    node(7, "async-start", [32], "scatter-add", ("0",))
    node(8, "async-done", [7])
    operands = [1] * 10
    operands[0], operands[3], operands[4] = 32, 8, 60
    node(9, "custom-call", operands, "fused_ep_moe_v2_fp4w_test")
    node(14, "tuple", [9])
    comp.root_id = 14

    rewritten = rewrite_moe_schedule(module.SerializeToString())
    assert rewritten is not None
    instructions = Module.FromString(rewritten).computations[0].instructions
    by_id = {n.id: n for n in instructions}
    assert json.loads(by_id[5].backend_config)["sparse_core_config"]["core_ids"] == [
        "0"
    ]
    assert 5 in by_id[2].control_predecessor_ids
    assert {8, 32} <= set(by_id[3].control_predecessor_ids)
    positions = {n.id: i for i, n in enumerate(instructions)}
    assert positions[5] < positions[2] < positions[3]
    assert positions[8] < positions[3] < positions[60]
    for n in instructions:
        for dependency in (*n.operand_ids, *n.control_predecessor_ids):
            assert positions[dependency] < positions[n.id]


@pytest.mark.cpu_test
def test_native_layer_without_activation_gather_is_left_alone():
    module = Module(entry_computation_id=1)
    comp = module.computations.add(id=1)
    for id, opcode, operands, marker in (
        (1, "parameter", (), ""),
        (4, "fusion", (1,), "gate"),
        (5, "async-start", (4,), "all_gather"),
        (6, "async-done", (5,), "all_gather"),
        (7, "custom-call", (6,), "moe_routing_plan/pallas_call"),
        (9, "custom-call", (7, 7, 1, 7, 1, 7, 1, 1, 1, 1), "fused_ep_moe_v2_fp4w_t"),
    ):
        n = comp.instructions.add(id=id, name=str(id), opcode=opcode)
        n.operand_ids.extend(operands)
        n.metadata.op_name = marker
    comp.root_id = 9
    assert rewrite_moe_schedule(module.SerializeToString()) is None


@pytest.mark.cpu_test
def test_first_native_layer_fills_its_metadata_wait_from_its_input():
    module = Module(entry_computation_id=1)
    comp = module.computations.add(id=1)

    def node(id, opcode, operands=(), marker=""):
        instruction = comp.instructions.add(id=id, name=str(id), opcode=opcode)
        instruction.operand_ids.extend(operands)
        instruction.metadata.op_name = marker

    node(1, "parameter")
    node(21, "custom-call", [1], "post_pre_rms")  # no MoE kernel before it
    node(4, "fusion", [21], "gate")
    node(5, "async-start", [4], "all_gather")
    node(6, "async-done", [5], "all_gather")
    node(40, "fusion", [21], "rowquant")
    node(2, "async-start", [40], "all_gather")
    node(3, "async-done", [2], "all_gather")
    node(30, "fusion", [21], "shared_gate_up")
    node(7, "custom-call", [6], "moe_routing_plan/pallas_call")
    node(9, "custom-call", [7, 7, 1, 7, 3, 7, 1, 1, 1, 1], "fused_ep_moe_v2_fp4w_t")
    node(14, "tuple", [9, 30])
    comp.root_id = 14

    rewritten = rewrite_moe_schedule(module.SerializeToString())
    by_id = {n.id: n for n in Module.FromString(rewritten).computations[0].instructions}
    assert 5 in by_id[30].control_predecessor_ids
    assert 30 in by_id[6].control_predecessor_ids
    assert 5 not in by_id[40].control_predecessor_ids


@pytest.mark.cpu_test
def test_ragged_gather_cloned_into_a_stage_program_is_matched_by_its_kernel():
    """A stage program clones the gather's SparseCore call, which drops the
    named scope: the call is matched by its kernel's name, and the count
    exchange XLA lifted out of it is pinned to the gather's core."""
    module = Module(entry_computation_id=1)
    comp = module.computations.add(id=1)

    def node(id, opcode, operands=(), marker="", cores=()):
        instruction = comp.instructions.add(id=id, name=str(id), opcode=opcode)
        instruction.operand_ids.extend(operands)
        instruction.metadata.op_name = marker
        if cores:
            instruction.backend_config = json.dumps(
                {"sparse_core_config": {"core_ids": list(cores)}}
            ).encode()

    node(1, "parameter")
    node(4, "fusion", [1], "gate")
    node(50, "fusion", [4], "row_count")
    node(51, "async-start", [50], "all_gather", ("0",))
    node(52, "async-done", [51], "all_gather")
    node(53, "bitcast", [52])
    node(40, "fusion", [1], "rowquant")
    node(2, "async-start", [40, 53], "ragged_chain_ag/mpmd_map", ("0",))
    node(3, "async-done", [2])
    node(5, "async-start", [4], "all_gather", ("0",))
    node(6, "async-done", [5], "all_gather")
    node(60, "fusion", [3, 40], "own_rows")
    node(32, "custom-call", [6], "moe_routing_plan_chunked/pallas_call")
    node(7, "async-start", [32], "scatter-add", ("0",))
    node(8, "async-done", [7])
    operands = [1] * 10
    operands[0], operands[3], operands[4] = 32, 8, 60
    node(9, "custom-call", operands, "fused_ep_moe_v2_fp4w_test")
    node(14, "tuple", [9])
    comp.root_id = 14

    rewritten = rewrite_moe_schedule(module.SerializeToString())
    assert rewritten is not None
    by_id = {n.id: n for n in Module.FromString(rewritten).computations[0].instructions}

    def cores(id):
        return json.loads(by_id[id].backend_config)["sparse_core_config"]["core_ids"]

    assert cores(2) == ["1"] and cores(51) == ["1"] and cores(5) == ["0"]
    assert 5 in by_id[2].control_predecessor_ids
    assert {8, 32} <= set(by_id[3].control_predecessor_ids)


@pytest.mark.cpu_test
@pytest.mark.parametrize("plan_offload", [False, True])
def test_ragged_layer_places_the_shared_down_in_a_later_wait(plan_offload):
    """The shared expert's down projection (behind its barrier) leaves the
    payload's wait, where its gate/up stays. It runs in the wait for the
    routing plan's offloaded scatter when the kernel reads one, else in the
    wait for the gather of the kernel's arrival scales before the combine."""
    module = Module(entry_computation_id=1)
    comp = module.computations.add(id=1)

    def node(id, opcode, operands=(), marker="", cores=()):
        instruction = comp.instructions.add(id=id, name=str(id), opcode=opcode)
        instruction.operand_ids.extend(operands)
        instruction.metadata.op_name = marker
        if cores:
            instruction.backend_config = json.dumps(
                {"sparse_core_config": {"core_ids": list(cores)}}
            ).encode()

    node(1, "parameter")
    node(20, "custom-call", [1] * 17, "fused_ep_moe_v2_fp4w_previous")
    node(21, "fusion", [20], "hidden")
    node(4, "fusion", [21], "gate")
    node(50, "fusion", [4], "row_count")
    node(40, "fusion", [21], "rowquant")
    node(2, "async-start", [40, 50], "ragged_chain_ag/mpmd_map", ("1",))
    node(3, "async-done", [2])
    node(5, "async-start", [4], "all_gather", ("0",))
    node(6, "async-done", [5], "all_gather")
    node(60, "fusion", [3, 40], "own_rows")
    node(32, "custom-call", [6], "moe_routing_plan_chunked/pallas_call")
    node(7, "async-start", [32], "scatter-add", ("0",))
    node(8, "async-done", [7])
    node(30, "fusion", [21], "shared_gate_up")
    node(31, "fusion", [30], "shared_down")
    node(33, "opt-barrier", [31], "_isolate_jax/optimization_barrier")
    # A metadata-independent kernel operand is filler work, never tail work.
    node(41, "fusion", [21], "kernel_operand")
    operands = [1] * 10
    operands[0], operands[1], operands[4] = 32, 41, 60
    operands[3] = 8 if plan_offload else 32
    node(9, "custom-call", operands, "fused_ep_moe_v2_fp4w_test")
    node(10, "get-tuple-element", [9])
    node(11, "async-start", [10, 32], "shard_map/gather", ("0",))
    node(12, "async-done", [11])
    node(13, "custom-call", [9, 12], "moe_v2_combine_t1024_k6_b64/pallas_call")
    node(34, "fusion", [13, 33], "shared_routed_add")
    node(14, "tuple", [34])
    comp.root_id = 14

    rewritten = rewrite_moe_schedule(module.SerializeToString())
    assert rewritten is not None
    instructions = Module.FromString(rewritten).computations[0].instructions
    by_id = {n.id: n for n in instructions}
    for filler in (30, 41):
        assert 5 in by_id[filler].control_predecessor_ids
        assert filler in by_id[6].control_predecessor_ids
    assert 9 not in by_id[41].control_predecessor_ids
    positions = {n.id: i for i, n in enumerate(instructions)}
    assert positions[5] < positions[30] < positions[6]
    window = (7, 8) if plan_offload else (11, 12)
    for tail in (31, 33):
        # Submitted first, the offload runs under the down projection.
        assert window[0] in by_id[tail].control_predecessor_ids
        assert tail in by_id[window[1]].control_predecessor_ids
        assert tail not in by_id[6].control_predecessor_ids
        assert positions[window[0]] < positions[tail] < positions[window[1]]
    if plan_offload:
        assert positions[33] < positions[9]
    else:
        assert positions[9] < positions[11] < positions[31] < positions[12]
    for n in instructions:
        for dependency in (*n.operand_ids, *n.control_predecessor_ids):
            assert positions[dependency] < positions[n.id]


@pytest.mark.cpu_test
def test_ragged_layer_runs_the_shared_epilogue_in_the_plan_scatter_wait():
    """The shared expert's gate/up matmul stays in the payload's wait; its
    SwiGLU, quantization and down projection run between the plan's scatter
    submissions and their completions."""
    module = Module(entry_computation_id=1)
    comp = module.computations.add(id=1)

    def node(id, opcode, operands=(), marker="", cores=(), kind=""):
        instruction = comp.instructions.add(id=id, name=str(id), opcode=opcode)
        instruction.operand_ids.extend(operands)
        instruction.metadata.op_name = marker
        instruction.fusion_kind = kind
        if cores:
            instruction.backend_config = json.dumps(
                {"sparse_core_config": {"core_ids": list(cores)}}
            ).encode()

    node(1, "parameter")
    node(20, "custom-call", [1] * 17, "fused_ep_moe_v2_fp4w_previous")
    node(21, "fusion", [20], "hidden")
    node(4, "fusion", [21], "gate", kind="kOutput")
    node(50, "fusion", [4], "row_count")
    node(40, "fusion", [21], "rowquant")
    node(2, "async-start", [40, 50], "ragged_chain_ag/mpmd_map", ("1",))
    node(3, "async-done", [2])
    node(5, "async-start", [4], "all_gather", ("0",))
    node(6, "async-done", [5], "all_gather")
    node(60, "fusion", [3, 40], "own_rows")
    node(32, "custom-call", [6], "moe_routing_plan_chunked/pallas_call")
    node(7, "async-start", [32], "scatter-add", ("0",))
    node(8, "async-done", [7])
    node(70, "async-start", [32], "scatter-add", ("0",))
    node(71, "async-done", [70])
    node(72, "bitcast", [71])
    node(29, "custom-call", [21], "shared_quant_rows/pallas_call")
    node(30, "fusion", [29], "shared_gate_up", kind="kOutput")
    node(35, "fusion", [30], "shared_swiglu", kind="kLoop")
    node(36, "custom-call", [35], "shared_quant_act/pallas_call")
    # The quantize returns (values, scales); the down reads both.
    node(37, "get-tuple-element", [36])
    node(38, "get-tuple-element", [36])
    node(31, "fusion", [37, 38], "shared_down", kind="kOutput")
    node(33, "opt-barrier", [31], "_isolate_jax/optimization_barrier")
    operands = [1] * 10
    operands[0], operands[3], operands[4], operands[5] = 32, 8, 60, 72
    node(9, "custom-call", operands, "fused_ep_moe_v2_fp4w_test")
    node(10, "get-tuple-element", [9])
    node(11, "async-start", [10, 32], "shard_map/gather", ("0",))
    node(12, "async-done", [11])
    node(13, "custom-call", [9, 12, 33], "moe_v2_combine_t1024_k6_b64/pallas_call")
    node(14, "tuple", [13])
    comp.root_id = 14

    rewritten = rewrite_moe_schedule(module.SerializeToString())
    assert rewritten is not None
    instructions = Module.FromString(rewritten).computations[0].instructions
    by_id = {n.id: n for n in instructions}
    positions = {n.id: i for i, n in enumerate(instructions)}
    for filler in (29, 30):
        assert 5 in by_id[filler].control_predecessor_ids
        assert filler in by_id[6].control_predecessor_ids
    for late in (35, 36, 31, 33):
        assert {7, 70} <= set(by_id[late].control_predecessor_ids)
        assert late in by_id[8].control_predecessor_ids
        assert late in by_id[71].control_predecessor_ids
        assert late not in by_id[6].control_predecessor_ids
        assert max(positions[7], positions[70]) < positions[late]
        assert positions[late] < min(positions[8], positions[71]) < positions[9]
    assert positions[5] < positions[30] < positions[6] < positions[32]
    for n in instructions:
        for dependency in (*n.operand_ids, *n.control_predecessor_ids):
            assert positions[dependency] < positions[n.id]
