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
"""MoE routing counts (layers/adapter/moe_routing_counts.py): the counts
route() adds inside a compiled forward, on the host and on the chip, and the
counts file."""

import json
import os
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import vllm.config
from vllm.model_executor.layers.fused_moe import RoutedExperts

from tests.distributed.tpu_test_utils import run_in_isolated_process
from tests.layers.adapter.test_expert_placement import ORDER, _Experts, _table
from vllm_torchtpu.additional_config_flags import moe_routing_counts_dir
from vllm_torchtpu.additional_config_sections import MOE_ROUTING_COUNTS_DIR_KEY
from vllm_torchtpu.layers.adapter import (
    expert_placement,
    moe_routing,
    moe_routing_counts,
    token_padding,
)
from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import VllmMoERunner
from vllm_torchtpu.layers.adapter.fused_moe_ep import FUSED_MOE_EP_OP_ATTR
from vllm_torchtpu.tools import build_expert_placement

E, TOPK = 8, 2
CPU = torch.device("cpu")


class _Runner(VllmMoERunner):
    """A TPU MoE runner with only what counting and placement read."""

    def __init__(
        self,
        layer=3,
        *,
        name=None,
        experts=E,
        topk=TOPK,
        dp_size=1,
        dp_rank=0,
        gathered=False,
        fused=False,
        custom_routing=False,
    ):
        torch.nn.Module.__init__(self)
        self.gate = torch.nn.Linear(3, experts, bias=False)
        self.routed_experts = _Experts(
            f"model.layers.{layer}.mlp.experts" if name is None else name,
            rank=0,
            experts=experts,
            shards=2,
            score_bias=None,
            hash_table=None,
        )
        self.routed_experts.moe_config.dp_size = dp_size
        self.routed_experts.moe_config.experts_per_token = topk
        # What VllmMoERunner.__init__ declares.
        self.routed_experts.capture_fn = None
        moe_routing_counts.declare(self.routed_experts)
        if custom_routing:
            self.routed_experts.custom_routing_function = lambda **kwargs: None
        self.moe_config = SimpleNamespace(
            dp_size=dp_size, dp_rank=dp_rank, is_sequence_parallel=False
        )
        # vLLM gathers the DP ranks' rows unless the method does it itself.
        self._method = SimpleNamespace(supports_internal_mk=not gathered)
        if fused:
            # What a successful fused EP prebuild records on the method.
            setattr(self._method, FUSED_MOE_EP_OP_ATTR, object())

    @property
    def _quant_method(self):
        return self._method


class _VllmExperts(RoutedExperts):
    """vLLM's routed experts type, with only a layer name."""

    def __init__(self, name):
        torch.nn.Module.__init__(self)
        self.layer_name = name


def _model(*runners):
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList(runners)
    return model


class _Clock:
    """Stands in for the `time` module, at the time a test sets."""

    gmtime = staticmethod(time.gmtime)
    strftime = staticmethod(time.strftime)

    def __init__(self, now):
        self.now = now

    def time(self):
        return self.now


class _Log:
    def __init__(self):
        self.warnings = []

    def warning(self, msg, *args):
        self.warnings.append(msg % args)

    def info(self, msg, *args):
        pass


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch):
    monkeypatch.setattr(moe_routing_counts, "_counted", [])
    monkeypatch.setattr(moe_routing_counts, "_writer", None)
    monkeypatch.delenv("TPU_EXPERT_PLACEMENT", raising=False)
    expert_placement.clear_cache()
    monkeypatch.setattr(expert_placement, "_APPLIED_LAYERS", {})
    monkeypatch.setattr(expert_placement, "_PERMUTED_LAYERS", set())
    yield
    expert_placement.clear_cache()


@pytest.fixture
def counts_dir(tmp_path):
    return tmp_path / "counts"


def _ranks(monkeypatch, tp_first=True, dp=0, pp=0):
    monkeypatch.setattr(
        moe_routing_counts,
        "get_tp_group",
        lambda: SimpleNamespace(is_first_rank=tp_first),
    )
    monkeypatch.setattr(
        moe_routing_counts, "get_dp_group", lambda: SimpleNamespace(rank_in_group=dp)
    )
    monkeypatch.setattr(
        moe_routing_counts, "get_pp_group", lambda: SimpleNamespace(rank_in_group=pp)
    )


def _padding(monkeypatch, rows, valid):
    state = token_padding.TokenPaddingState.create(rows, CPU)
    state.update(valid, rows)
    monkeypatch.setattr(token_padding, "_padding_state", state)


def _ids(rows, seed=0):
    rng = np.random.default_rng(seed)
    return torch.from_numpy(rng.integers(0, E, size=(rows, TOPK), dtype=np.int32))


def _route(monkeypatch, layer, ids):
    """moe_routing.route with the experts it picks fixed to `ids`."""
    weights = torch.ones(ids.shape, dtype=torch.float32)
    monkeypatch.setattr(moe_routing, "_select_routing", lambda *args: (weights, ids))
    got_weights, got_ids = moe_routing.route(layer, None, None)
    assert got_weights is weights and got_ids is ids


def _picked(layer, hidden_states, router_logits, *args):
    """moe_routing._select_routing for a forward handed the experts it picks
    as its router logits."""
    return router_logits.float(), router_logits


def _read(path):
    with np.load(path) as data:
        # Each layer's table index and routes, nothing else.
        assert set(data.files) == {"counts", "layers"}
    layers, counts = build_expert_placement.load_counts_file(path)
    return counts, layers.tolist()


def test_counting_is_off_without_the_switch(monkeypatch, tmp_path):
    runner = _Runner()
    moe_routing_counts.setup(_model(runner), CPU, "")
    layer = runner.routed_experts
    assert moe_routing_counts.routing_counts(layer) is None
    assert getattr(layer, moe_routing_counts.DP_RANK_ATTR) is None
    # Returns before any tensor op.
    moe_routing_counts.count(layer, object())
    _ranks(monkeypatch)
    moe_routing_counts.start_writing()
    moe_routing_counts.write(final=True)
    assert moe_routing_counts._writer is None
    assert list(tmp_path.iterdir()) == []


def test_route_counts_only_the_real_rows(counts_dir, monkeypatch):
    runner = _Runner()
    moe_routing_counts.setup(_model(runner), CPU, str(counts_dir))
    layer = runner.routed_experts
    _padding(monkeypatch, rows=8, valid=5)
    ids = _ids(8)
    _route(monkeypatch, layer, ids)
    counts = moe_routing_counts.routing_counts(layer)
    assert counts is not None and counts.dtype == torch.int32
    # A buffer of the layer, which the compiled forward adds to in place.
    assert dict(layer.named_buffers())[moe_routing_counts.COUNTS_ATTR] is counts
    want = np.bincount(ids[:5].numpy().ravel(), minlength=E)
    np.testing.assert_array_equal(counts.numpy(), want)
    # The padded rows route too: counting them would give another answer.
    assert not np.array_equal(np.bincount(ids.numpy().ravel(), minlength=E), want)
    _route(monkeypatch, layer, ids)
    np.testing.assert_array_equal(counts.numpy(), 2 * want)


def test_gathered_rows_count_only_this_ranks_block(counts_dir, monkeypatch):
    gathered = _Runner(3, dp_size=4, dp_rank=2, gathered=True)
    local = _Runner(5, dp_size=4, dp_rank=2)
    moe_routing_counts.setup(_model(gathered, local), CPU, str(counts_dir))
    assert gathered.do_naive_dispatch_combine and not local.do_naive_dispatch_combine
    _padding(monkeypatch, rows=8, valid=5)
    ids = _ids(32)
    moe_routing_counts.count(gathered.routed_experts, ids)
    np.testing.assert_array_equal(
        moe_routing_counts.routing_counts(gathered.routed_experts).numpy(),
        np.bincount(ids[16:21].numpy().ravel(), minlength=E),
    )
    # A layer handed only this rank's rows counts their real ones.
    moe_routing_counts.count(local.routed_experts, ids[:8])
    np.testing.assert_array_equal(
        moe_routing_counts.routing_counts(local.routed_experts).numpy(),
        np.bincount(ids[:5].numpy().ravel(), minlength=E),
    )


class _Backbone(torch.nn.Module):
    """Routes as the backbone's MoE layers do: `gathered` is handed every DP
    rank's rows, `local` only this rank's. Returns a result of its own, as the
    backbone returns hidden states."""

    def __init__(self, gathered, local):
        super().__init__()
        self.gathered = gathered
        self.local = local

    def forward(self, gathered_ids, local_ids):
        moe_routing.route(self.gathered, gathered_ids, gathered_ids)
        moe_routing.route(self.local, local_ids, local_ids)
        return gathered_ids.sum() + local_ids.sum()


def test_one_compiled_forward_counts_every_bucket(counts_dir, monkeypatch):
    """Compiled as vLLM compiles the backbone, one trace for every bucket with
    every guard dropped, route() adds the real rows of each forward to the
    layers' buffers: this rank's block of gathered DP rows, or its own rows."""
    gathered = _Runner(3, dp_size=2, dp_rank=1, gathered=True)
    local = _Runner(5, dp_size=2, dp_rank=1)
    moe_routing_counts.setup(_model(gathered, local), CPU, str(counts_dir))
    monkeypatch.setattr(moe_routing, "_select_routing", _picked)
    state = token_padding.TokenPaddingState.create(32, CPU)
    monkeypatch.setattr(token_padding, "_padding_state", state)
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    torch._dynamo.reset()
    forward = torch.compile(
        _Backbone(gathered.routed_experts, local.routed_experts),
        backend=backend,
        fullgraph=True,
        dynamic=True,
        options={"guard_filter_fn": torch.compiler.skip_all_guards_unsafe},
    )
    want = np.zeros((2, E), dtype=np.int64)
    for i, (bucket, valid) in enumerate([(16, 16), (32, 9), (16, 5)]):
        state.update(valid, bucket)
        gathered_ids, local_ids = _ids(2 * bucket, seed=2 * i), _ids(bucket, 2 * i + 1)
        forward(gathered_ids, local_ids)
        mine = gathered_ids[bucket : bucket + valid]
        want[0] += np.bincount(mine.numpy().ravel(), minlength=E)
        want[1] += np.bincount(local_ids[:valid].numpy().ravel(), minlength=E)

    assert len(graphs) == 1
    for row, runner in zip(want, (gathered, local)):
        counts = moe_routing_counts.routing_counts(runner.routed_experts)
        np.testing.assert_array_equal(counts.numpy(), row)
        # Only the real rows: 16 + 9 + 5.
        assert counts.sum().item() == 30 * TOPK


# The test below runs on the chip, in a spawned child, and spawns_tpu_workers
# runs it before tests that hold the chip in-process.


def _counts_reach_the_file_on_tpu():
    from torch_tpu._internal import execution_mode

    # The engine runs eager ops in this mode.
    execution_mode.eager_mode = execution_mode.EagerMode.DEFER_AND_FUSE
    os.environ.pop("TPU_EXPERT_PLACEMENT", None)
    tpu = torch.device("tpu")
    rows, experts, topk = 96, 512, 10
    gathered = _Runner(
        3, experts=experts, topk=topk, dp_size=2, dp_rank=1, gathered=True
    )
    local = _Runner(5, experts=experts, topk=topk, dp_size=2, dp_rank=1)
    moe_routing_counts.setup(_model(gathered, local), tpu, tempfile.mkdtemp())
    moe_routing._select_routing = _picked
    state = token_padding.TokenPaddingState.create(rows, tpu)
    token_padding.set_padding_state(state)
    # This rank writes its counts file, started before the counted forwards
    # as after warm-up.
    moe_routing_counts.get_tp_group = lambda: SimpleNamespace(is_first_rank=True)
    moe_routing_counts.get_dp_group = lambda: SimpleNamespace(rank_in_group=1)
    moe_routing_counts.get_pp_group = lambda: SimpleNamespace(rank_in_group=0)
    moe_routing_counts.start_writing()
    torch._dynamo.reset()
    # One static program per input size, as the TPU backend has no dynamic
    # shapes.
    forward = torch.compile(
        _Backbone(gathered.routed_experts, local.routed_experts),
        backend="tpu",
        fullgraph=True,
        dynamic=False,
    )
    rng = np.random.default_rng(0)
    want = np.zeros((2, experts), dtype=np.int64)
    compiles = None
    for valid in (rows, 37):
        state.update(valid, rows)
        gathered_ids = rng.integers(0, experts, size=(2 * rows, topk), dtype=np.int32)
        local_ids = rng.integers(0, experts, size=(rows, topk), dtype=np.int32)
        forward(
            torch.from_numpy(gathered_ids).to(tpu), torch.from_numpy(local_ids).to(tpu)
        )
        mine = gathered_ids[rows : rows + valid]
        want[0] += np.bincount(mine.ravel(), minlength=experts)
        want[1] += np.bincount(local_ids[:valid].ravel(), minlength=experts)
        if compiles is None:
            compiles = torch.tpu._get_cache_stats().num_compilations
    moe_routing_counts.write(final=True)

    counts, layers = _read(moe_routing_counts._writer.path)
    assert layers == [3, 5]
    np.testing.assert_array_equal(counts, want)
    # Only the real rows: 96 + 37 per layer.
    assert counts.sum(axis=1).tolist() == [133 * topk] * 2
    # Other real rows are data, and the counts reach the host as whole
    # buffers: nothing compiles after the first forward.
    assert torch.tpu._get_cache_stats().num_compilations == compiles


@pytest.mark.tpu_test
@pytest.mark.spawns_tpu_workers
def test_counts_reach_the_file_on_tpu():
    """On the chip, a compiled forward adds the real rows of each step to
    the layers' counts buffers, this rank's block of gathered DP rows
    included, and the counts file holds them."""
    run_in_isolated_process(_counts_reach_the_file_on_tpu)


def test_counts_of_a_placed_layer_are_per_checkpoint_expert(
    counts_dir, tmp_path, monkeypatch
):
    table = tmp_path / "placement.json"
    table.write_text(json.dumps(_table()))
    monkeypatch.setenv("TPU_EXPERT_PLACEMENT", str(table))
    text_config = SimpleNamespace(num_hidden_layers=6)
    config = SimpleNamespace(model_config=SimpleNamespace(hf_text_config=text_config))
    monkeypatch.setattr(vllm.config, "get_current_vllm_config", lambda: config)
    expert_placement._target_layers.cache_clear()
    placed, linear = _Runner(3), _Runner(4)
    assert expert_placement.apply(placed) and not expert_placement.apply(linear)
    moe_routing_counts.setup(_model(placed, linear), CPU, str(counts_dir))
    _padding(monkeypatch, rows=4, valid=4)
    # The placed layer's router picks slots.
    slots = torch.tensor([[0, 1], [0, 5], [6, 3], [0, 7]], dtype=torch.int32)
    _route(monkeypatch, placed.routed_experts, slots)
    _route(monkeypatch, linear.routed_experts, slots)
    _ranks(monkeypatch)
    moe_routing_counts.start_writing()
    path = moe_routing_counts._writer.path
    # Counted before the writer starts: the memory profile and warm-up.
    assert not _read(path)[0].any()
    _route(monkeypatch, placed.routed_experts, slots)
    _route(monkeypatch, linear.routed_experts, slots)
    moe_routing_counts.write(final=True)
    counts, layers = _read(path)
    assert layers == [3, 4]
    per_slot = np.bincount(slots.numpy().ravel(), minlength=E)
    per_expert = np.zeros(E, dtype=np.int64)
    for slot in slots.numpy().ravel():
        per_expert[ORDER[slot]] += 1
    assert not np.array_equal(per_expert, per_slot)
    np.testing.assert_array_equal(counts, [per_expert, per_slot])


@pytest.mark.parametrize(
    "runners, error, match",
    [
        ([dict(fused=True)], NotImplementedError, "fused kernel picks"),
        ([dict(custom_routing=True)], ValueError, "no MoE layer of the model"),
        (
            [dict(layer=3), dict(layer=4, experts=2 * E)],
            NotImplementedError,
            "a placement table holds one count",
        ),
    ],
)
def test_layers_counting_cannot_serve_are_refused(counts_dir, runners, error, match):
    with pytest.raises(error, match=match):
        moe_routing_counts.setup(
            _model(*(_Runner(**r) for r in runners)), CPU, str(counts_dir)
        )


@pytest.mark.parametrize("next_to_a_runner", [False, True])
def test_experts_without_a_runner_are_refused(counts_dir, next_to_a_runner):
    """Experts a model keeps without their runner (Muse Spark) are routed by
    the model itself, so `moe_routing.route` never counts them."""
    layers = [_VllmExperts("model.layers.5.mlp.experts")]
    if next_to_a_runner:
        runner = _Runner(3)
        runner.routed_experts = _VllmExperts("model.layers.3.mlp.experts")
        layers.insert(0, runner)
    with pytest.raises(
        NotImplementedError, match=r"layers \['model\.layers\.5\.mlp\.experts'\]:"
    ):
        moe_routing_counts.setup(_model(*layers), CPU, str(counts_dir))


@pytest.mark.parametrize(
    "left_out, reason",
    [
        (dict(layer=4, custom_routing=True), "custom routing function"),
        (dict(name="model.shared_moe.experts"), "has no layer index"),
    ],
)
def test_layers_no_placement_can_place_are_left_out(
    counts_dir, monkeypatch, left_out, reason
):
    log = _Log()
    monkeypatch.setattr(moe_routing_counts, "logger", log)
    counted, other = _Runner(3), _Runner(**left_out)
    moe_routing_counts.setup(_model(counted, other), CPU, str(counts_dir))
    assert moe_routing_counts.routing_counts(counted.routed_experts) is not None
    assert moe_routing_counts.routing_counts(other.routed_experts) is None
    assert [index for index, _ in moe_routing_counts._counted] == [3]
    (warning,) = log.warnings
    assert other.routed_experts.layer_name in warning and reason in warning


def test_a_model_without_moe_layers_counts_nothing(counts_dir, monkeypatch):
    log = _Log()
    monkeypatch.setattr(moe_routing_counts, "logger", log)
    moe_routing_counts.setup(_model(torch.nn.Linear(3, 3)), CPU, str(counts_dir))
    assert moe_routing_counts._counted == []
    (warning,) = log.warnings
    assert "no MoE layer here to count" in warning
    _ranks(monkeypatch)
    moe_routing_counts.start_writing()
    assert moe_routing_counts._writer is None
    assert not counts_dir.exists()


def test_an_unwritable_counts_dir_fails_at_load(tmp_path):
    (tmp_path / "file").write_text("")
    with pytest.raises(OSError):
        moe_routing_counts.setup(_model(_Runner()), CPU, str(tmp_path / "file" / "sub"))


@pytest.mark.parametrize(
    "additional_config, want",
    [
        (None, ""),
        ({}, ""),
        ({MOE_ROUTING_COUNTS_DIR_KEY: None}, ""),
        ({MOE_ROUTING_COUNTS_DIR_KEY: ""}, ""),
        ({MOE_ROUTING_COUNTS_DIR_KEY: "/data/counts"}, "/data/counts"),
    ],
)
def test_the_counts_dir_is_read_from_the_config(additional_config, want):
    config = SimpleNamespace(additional_config=additional_config)
    assert moe_routing_counts_dir(config) == want
    # A config without additional_config, such as a test stub, counts nothing.
    assert moe_routing_counts_dir(SimpleNamespace()) == ""


@pytest.mark.parametrize(
    "value", ["gs://bucket/counts", "s3://bucket/counts", "file:///tmp/counts", 3]
)
def test_the_counts_dir_must_be_a_local_path(value):
    """The counts files are written to a local directory only: a URI or a
    non-string value is refused where the config is read, at startup
    (tests/platforms/test_tpu_platform.py) and in the runner."""
    config = SimpleNamespace(additional_config={MOE_ROUTING_COUNTS_DIR_KEY: value})
    with pytest.raises(ValueError, match="must be a local directory path"):
        moe_routing_counts_dir(config)


def test_an_existing_counts_dir_that_refuses_files_fails_at_load(
    counts_dir, monkeypatch
):
    """The probe file refuses it; root ignores directory permissions."""
    counts_dir.mkdir()

    def refuse(*, dir):
        assert dir == str(counts_dir)
        raise PermissionError(13, "Permission denied", dir)

    monkeypatch.setattr(tempfile, "TemporaryFile", refuse)
    with pytest.raises(OSError, match="Permission denied"):
        moe_routing_counts.setup(_model(_Runner()), CPU, str(counts_dir))


def test_counts_file_minutes_wrap_and_shutdown(counts_dir, monkeypatch):
    clock = _Clock(1000.5)
    monkeypatch.setattr(moe_routing_counts, "time", clock)
    first, second = _Runner(3), _Runner(7)
    moe_routing_counts.setup(_model(first, second), CPU, str(counts_dir))
    first_counts = moe_routing_counts.routing_counts(first.routed_experts)
    second_counts = moe_routing_counts.routing_counts(second.routed_experts)
    first_counts.add_(5)
    _ranks(monkeypatch, dp=1, pp=2)
    moe_routing_counts.start_writing()
    # Named by both parallel axes that write one, then host, process and start.
    (path,) = counts_dir.iterdir()
    assert path.name.startswith("routing-counts-dp1-pp2-") and path.suffix == ".npz"
    counts, layers = _read(path)
    assert layers == [3, 7]
    assert counts.dtype == np.int64 and counts.shape == (2, E) and not counts.any()

    clock.now = 1019.9
    first_counts.add_(7)
    second_counts.add_(1)
    moe_routing_counts.write()
    assert not _read(path)[0].any()
    clock.now = 1020.0
    moe_routing_counts.write()
    np.testing.assert_array_equal(_read(path)[0], [[7] * E, [1] * E])
    # The write moved the next one to the next whole minute.
    first_counts.add_(1)
    clock.now = 1079.9
    moe_routing_counts.write()
    np.testing.assert_array_equal(_read(path)[0], [[7] * E, [1] * E])

    # Totals stay exact across the int32 wrap of the device counts.
    first_counts.fill_(2**31 - 1)
    moe_routing_counts.write(final=True)
    before = _read(path)[0][0, 0]
    assert before == 2**31 - 1 - 5
    first_counts.fill_(-(2**31) + 9)
    moe_routing_counts.write(final=True)
    assert _read(path)[0][0, 0] == before + 10
    # The rewrites leave no temporary file behind.
    assert list(counts_dir.iterdir()) == [path]


def test_only_the_first_tp_rank_writes_and_write_errors_warn(counts_dir, monkeypatch):
    clock = _Clock(1000.5)
    monkeypatch.setattr(moe_routing_counts, "time", clock)
    log = _Log()
    monkeypatch.setattr(moe_routing_counts, "logger", log)
    runner = _Runner()
    moe_routing_counts.setup(_model(runner), CPU, str(counts_dir))
    counts = moe_routing_counts.routing_counts(runner.routed_experts)
    _ranks(monkeypatch, tp_first=False)
    moe_routing_counts.start_writing()
    assert moe_routing_counts._writer is None
    assert list(counts_dir.iterdir()) == []

    _ranks(monkeypatch)
    moe_routing_counts.start_writing()
    (path,) = counts_dir.iterdir()
    counts.add_(3)
    savez = np.savez

    def full_disk(*args, **kwargs):
        raise OSError("no space left on device")

    monkeypatch.setattr(np, "savez", full_disk)
    clock.now = 1020.0
    moe_routing_counts.write()
    assert len(log.warnings) == 1 and "not written" in log.warnings[0]
    # The previous file stays whole, and the failed attempt's temporary file
    # is gone.
    assert list(counts_dir.iterdir()) == [path]
    assert not _read(path)[0].any()
    monkeypatch.setattr(np, "savez", savez)
    counts.add_(4)
    clock.now = 1080.0
    moe_routing_counts.write()
    np.testing.assert_array_equal(_read(path)[0], [[7] * E])


def test_routes_counted_before_leave_out_stay_out_of_the_file(counts_dir, monkeypatch):
    """The pipeline chunk profile's forwards run after the file starts."""
    runner = _Runner()
    moe_routing_counts.setup(_model(runner), CPU, str(counts_dir))
    counts = moe_routing_counts.routing_counts(runner.routed_experts)
    _ranks(monkeypatch)
    moe_routing_counts.start_writing()
    (path,) = counts_dir.iterdir()
    counts.add_(5)
    moe_routing_counts.leave_out_counted()
    counts.add_(2)
    moe_routing_counts.write(final=True)
    np.testing.assert_array_equal(_read(path)[0], [[2] * E])


def test_a_step_with_tokens_writes_before_its_forward(monkeypatch):
    """`TPUModelRunner.execute_model` calls `write` on every step that
    schedules tokens, before the step's inputs or forward."""
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    class _Written(Exception):
        pass

    def write():
        raise _Written

    monkeypatch.setattr(moe_routing_counts, "write", write)
    runner = SimpleNamespace(
        execute_model_state=None,
        _adaptive_verification=None,
        _mtp_prefill_only=False,
        _update_states=lambda scheduler_output: None,
        _routed_experts=None,
        scheduler_config=SimpleNamespace(async_scheduling=False),
    )
    with pytest.raises(_Written):
        TPUModelRunner.execute_model(
            runner, SimpleNamespace(total_num_scheduled_tokens=4)
        )


def test_counts_files_feed_the_table_builder(counts_dir, monkeypatch, tmp_path):
    runners = [_Runner(3), _Runner(5)]
    moe_routing_counts.setup(_model(*runners), CPU, str(counts_dir))
    _ranks(monkeypatch)
    moe_routing_counts.start_writing()
    rng = np.random.default_rng(0)
    rows = rng.integers(1, 100, size=(2, E))
    for runner, row in zip(runners, rows):
        counts = moe_routing_counts.routing_counts(runner.routed_experts)
        counts.copy_(torch.from_numpy(row.astype(np.int32)))
    moe_routing_counts.write(final=True)
    out = tmp_path / "placement.json"
    build_expert_placement.main([str(counts_dir), "-o", str(out), "--ep-size", "2"])
    placement = expert_placement.parse(json.loads(out.read_text()))
    assert set(placement.layers) == {3, 5}
    for layer, ranks in zip((3, 5), build_expert_placement.balance(rows, 2)):
        assert placement.ranks(layer) == tuple(map(tuple, ranks))


def test_the_counts_dir_stays_out_of_the_config_hash():
    """Every engine reads the directory from its config, and the compile key
    holds only whether routes are counted (tests/compilation)."""
    from vllm_torchtpu.runner.utils import HASH_IGNORED_ADDITIONAL_CONFIG_KEYS

    assert MOE_ROUTING_COUNTS_DIR_KEY in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS
