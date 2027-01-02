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
"""Per-token-bucket graph specialization.

vLLM's real compile pipeline (``@support_torch_compile`` -> ``VllmBackend`` ->
``PiecewiseBackend`` -> the real ``TpuCompilerAdaptor``) drives a fake torch_tpu
backend whose "executable" records the structure it was compiled from, so a test
can tell which trace's executable served a bucket.

Every case that compiles runs in a spawned child: driving torch.compile on a TPU
host makes PJRT claim the chip for the life of the process, and the pytest parent
holding it breaks every later test that starts a worker or an engine core. Same
reason, and same shape, as tests/distributed/tpu_test_utils.py.
"""

import contextlib
import dataclasses
import gc
import importlib
import multiprocessing
import os
import traceback
import weakref
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import sympy
import torch
import vllm
from torch import fx, nn
from torch._dynamo.source import LocalSource, TensorProperty, TensorPropertySource
from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv
from torch.utils._sympy.value_ranges import ValueRanges
from vllm.compilation.decorators import support_torch_compile
from vllm.config import (
    CompilationConfig,
    CompilationMode,
    DeviceConfig,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.forward_context import set_forward_context

import vllm_torchtpu
import vllm_torchtpu.env_override
from vllm_torchtpu.compilation import shape_variants, tpu_compiler
from vllm_torchtpu.compilation.shape_variants import unsupported_reason
from vllm_torchtpu.layers.adapter import (
    sequence_parallel,
    small_all_reduce_op,
    token_padding,
)

if not hasattr(vllm, "__version__"):  # namespace-package quirk in the CPU image
    import importlib.metadata

    vllm.__version__ = importlib.metadata.version("vllm")

HIDDEN = 8
MAX_TOKENS = 16384
BUCKETS = [16, 2048, 4096]

_lib = torch.library.Library("tpu_shape_variants_test", "FRAGMENT")
_lib.define("wave(Tensor x) -> Tensor")
_lib.impl("wave", lambda x: x + 1.0, "CPU")
torch.library.register_fake(
    "tpu_shape_variants_test::wave", lambda x: torch.empty_like(x)
)
WAVE = torch.ops.tpu_shape_variants_test.wave
# Stands in for the small-collective kernels: same operands, opaque to Dynamo.
_lib.define("small_collective(Tensor x, Tensor rank) -> Tensor")
_lib.impl("small_collective", lambda x, rank: x.clone(), "CPU")
torch.library.register_fake(
    "tpu_shape_variants_test::small_collective", lambda x, rank: torch.empty_like(x)
)

_lib.define("split(Tensor x) -> Tensor")
_lib.impl("split", lambda x: x + 1.0, "CPU")
torch.library.register_fake(
    "tpu_shape_variants_test::split", lambda x: torch.empty_like(x)
)
SPLIT = torch.ops.tpu_shape_variants_test.split


@support_torch_compile(dynamic_arg_dims={"x": 0})
class WaveModel(nn.Module):
    """One opaque call per 2048 tokens -- the shape of commit 2e3e9a495."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        waves = (x.shape[0] + 2047) // 2048
        return torch.cat([WAVE(chunk) for chunk in torch.chunk(x, waves)])


@support_torch_compile(dynamic_arg_dims={"x": 0})
class SplitWaveModel(nn.Module):
    """Two subgraphs separated by a fixed split op; the second specializes."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = SPLIT(x + 1.0)
        waves = (x.shape[0] + 2047) // 2048
        return torch.cat([WAVE(chunk) for chunk in torch.chunk(x, waves)])


@support_torch_compile(dynamic_arg_dims={"x": 0})
class LiftOrderModel(nn.Module):
    """A weight and a buffer read after a split op, in an order that depends
    on the token count: the trace of a one-wave bucket lifts the weight first
    and the trace of a two-wave bucket the buffer first. Their shapes differ,
    so an executable called with them in the wrong order can tell."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.full((HIDDEN,), 2.0), requires_grad=False)
        self.register_buffer("shift", torch.ones(1, HIDDEN))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = SPLIT(x + 1.0)
        waves = (x.shape[0] + 2047) // 2048
        # Dynamo lifts a weight or buffer where the trace first reads it.
        x = (x + self.shift) * self.scale if waves > 1 else x * self.scale + self.shift
        return torch.cat([WAVE(chunk) for chunk in torch.chunk(x, waves)])


@support_torch_compile(dynamic_arg_dims={"x": 0})
class MovePastModel(nn.Module):
    """A weight read after a split op, before the split op's output in the
    trace of a two-wave bucket and after it in the trace of a one-wave bucket.
    The subgraph after the split takes its inputs in order of first use, so
    the weight, a graph input, moves past the split op's output, an
    intermediate. Their shapes differ, so a positional match refuses."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.full((HIDDEN,), 2.0), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = SPLIT(x + 1.0)
        waves = (x.shape[0] + 2047) // 2048
        x = (self.scale + 1.0) * x if waves > 1 else x * self.scale
        return torch.cat([WAVE(chunk) for chunk in torch.chunk(x, waves)])


@support_torch_compile(dynamic_arg_dims={"x": 0})
class TieredModel(nn.Module):
    """Three structures, so a graph that over-claims its buckets is caught."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.shape[0]
        waves = 4 if tokens >= 8192 else (2 if tokens >= 4096 else 1)
        return torch.cat([WAVE(chunk) for chunk in torch.chunk(x, waves)])


@support_torch_compile(dynamic_arg_dims={"x": 0})
class FlatModel(nn.Module):
    """Same op, no dependence on the token count."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return WAVE(x)


def _small_collective_input(x: torch.Tensor) -> torch.Tensor:
    # The bridge takes bf16 rows whose width is a whole number of lane tiles.
    return x.to(torch.bfloat16).repeat(1, 128 // HIDDEN)


@support_torch_compile(dynamic_arg_dims={"x": 0})
class SmallAllReduceModel(nn.Module):
    """A TP all-reduce through the small-collective bridge (rows <= MAX_ROWS take
    the kernel), with ``wave`` as vLLM's all-reduce."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = small_all_reduce_op.all_reduce_or(_small_collective_input(x), (0,), WAVE)
        return y.float()[:, :HIDDEN]


@support_torch_compile(dynamic_arg_dims={"x": 0})
class SmallCombineModel(nn.Module):
    """The same for the DP combine, with ``wave`` as vLLM's reduce-scatter."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = small_all_reduce_op.dp_combine_or(_small_collective_input(x), WAVE)
        return y.float()[:, :HIDDEN]


@support_torch_compile(dynamic_arg_dims={"x": 0, "y": 0})
class ReplicaModel(nn.Module):
    """Large buckets also read a second weight, as a sequence-parallel variant
    reads its weight replica, and split ``y`` rather than adding it to ``x``,
    so their trace keeps a size of its own for ``y``."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(HIDDEN), requires_grad=False)
        self.replica = nn.Parameter(torch.ones(3, HIDDEN), requires_grad=False)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if x.shape[0] >= 2048:
            y_half = y.unflatten(0, (2, -1))[0].sum()
            return WAVE(x * self.replica.sum(0) * self.weight + y_half)
        return WAVE(x * self.weight + y)


# The stand-in row threshold of sequence-parallel MoE: a step of at least this
# many rows is sliced over TP, a smaller one runs replicated.
SP_ROWS = 4096


@support_torch_compile(dynamic_arg_dims={"x": 0})
class RowGatedPaddingModel(nn.Module):
    """A sequence-parallel MoE layer's padding mask under row gating: a sliced
    step reads this TP rank's shard of the step's mask, a replicated one the
    whole mask. The model branches on the token count, as the Qwen3.5 patch
    does, and the sliced side has two wave ops."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        waves = 2 if x.shape[0] >= SP_ROWS else 1
        x = token_padding.mask_router_logits_for_padding(x, is_sequence_parallel=True)
        return torch.cat([WAVE(chunk) for chunk in torch.chunk(x, waves)])


@dataclasses.dataclass
class FakeExecutable:
    """Picklable stand-in for torch_tpu's compiled executable.

    A real one has its bucket's shapes baked in, so it is the giveaway when the
    wrong graph serves a bucket: it returns the rows it was compiled for.
    """

    rows: int
    waves: int
    # The shapes of the tensor inputs, in the order of the graph this was
    # compiled from.
    arg_shapes: tuple = ()

    def __call__(self, *args):
        CALLS.append((self.rows, self.waves))
        ARG_ORDER.append(
            (self.rows, self.waves, _tensor_shapes(args) == self.arg_shapes)
        )
        ARGS.append(
            [
                (tuple(a.shape), a.flatten()[0].item()) if torch.is_tensor(a) else a
                for a in args
            ]
        )
        return (torch.zeros(self.rows, HIDDEN),)

    def serialize(self):
        """Stand in for the bundled AOTAutograd entry.

        A method rather than an attribute set per instance: the adaptor pickles
        whatever this returns, and a closure in the instance __dict__ would not
        survive that. The real entry bundles a wrapper around an executable;
        here the executable is the whole runnable, so it is its own entry.
        """
        return self


CALLS: list[tuple[int, int]] = []
# (rows, waves, whether the call's tensor shapes came in the compiled order)
ARG_ORDER: list[tuple[int, int, bool]] = []


def _tensor_shapes(values) -> tuple:
    return tuple(
        tuple(int(d) for d in v.shape) for v in values if isinstance(v, torch.Tensor)
    )


ARGS: list[list] = []  # inputs per call; a tensor as (shape, first element)


class FakeTpuBackend:
    """torch_tpu's TpuBackend, minus torch_tpu. Everything above it is real.

    Mirrors the one part of the real contract the compiler adaptor depends on:
    the returned runnable carries ``serialize()``, which hands back a picklable
    bundled entry holding both the wrapper and the executable. The adaptor
    caches that entry and nothing else, so a fake without it silently disables
    the disk cache and every warm start recompiles.
    """

    def __init__(self) -> None:
        self.compiled: list[tuple[int, int]] = []  # (bucket, waves)

    def __call__(self, graph: fx.GraphModule, example_inputs):
        rows = max(t.shape[0] for t in example_inputs if isinstance(t, torch.Tensor))
        waves = sum(1 for node in graph.graph.nodes if "wave" in str(node.target))
        self.compiled.append((rows, waves))
        return FakeExecutable(rows, waves, _tensor_shapes(example_inputs))


@dataclasses.dataclass
class Starts:
    """Traces vs artifact reloads.

    ``VllmBackend.__call__`` -- and its "Dynamo bytecode transform time" log
    line -- fire on a reload too, and vLLM's counters are zeroed by every
    ``reset_compile_wrapper``, so count the two entry points directly.
    """

    traced: int = 0
    loaded: int = 0


def count_starts() -> Starts:
    from vllm.compilation import decorators
    from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper

    counts = Starts()
    load, compile_ = (
        decorators._try_load_aot_compiled_fn,
        TorchCompileWithNoGuardsWrapper.aot_compile,
    )

    def counted_load(model, path):
        found = load(model, path)
        counts.loaded += found is not None
        return found

    def counted_compile(self, *args, **kwargs):
        counts.traced += 1
        return compile_(self, *args, **kwargs)

    decorators._try_load_aot_compiled_fn = counted_load
    TorchCompileWithNoGuardsWrapper.aot_compile = counted_compile
    return counts


def make_config(splitting_ops=None) -> VllmConfig:
    from vllm.platforms import current_platform

    # TpuPlatform.check_and_update_config() needs a fully built ModelConfig and
    # the cache-key hash reads it; this test only needs the compile pipeline.
    original = type(current_platform).check_and_update_config
    type(current_platform).check_and_update_config = classmethod(
        lambda cls, config: None
    )
    try:
        config = VllmConfig(
            device_config=DeviceConfig(device="cpu"),
            scheduler_config=SchedulerConfig(
                max_num_batched_tokens=MAX_TOKENS,
                max_model_len=MAX_TOKENS,
                is_encoder_decoder=False,
            ),
            compilation_config=CompilationConfig(
                mode=CompilationMode.VLLM_COMPILE,
                backend="",  # defers to TpuPlatform.get_compile_backend()
                compile_sizes=list(BUCKETS),
                splitting_ops=splitting_ops or [],
                cudagraph_capture_sizes=[],
            ),
        )
    finally:
        type(current_platform).check_and_update_config = original
    for field in dataclasses.fields(config.compilation_config.pass_config):
        if isinstance(getattr(config.compilation_config.pass_config, field.name), bool):
            setattr(config.compilation_config.pass_config, field.name, False)
    # The TPU platform patches this away: torch_tpu rejects SymInt shapes, so
    # only the exact buckets are ever compiled (vllm_torchtpu/__init__.py).
    type(config.compilation_config).get_compile_ranges = lambda self: []
    return config


def prepare(cache_root: str, splitting_ops=None, aot=True):
    """What the pipeline needs, set up inside the child process."""
    os.environ.update(
        VLLM_CACHE_ROOT=cache_root,
        VLLM_DISABLE_COMPILE_CACHE="0",
        VLLM_USE_AOT_COMPILE="1" if aot else "0",
        VLLM_USE_MEGA_AOT_ARTIFACT="0",
    )
    # The cache keys hash a ModelConfig these tests do not build.
    tpu_compiler.compute_tpu_compilation_hash = lambda config: "test"
    # TpuPlatform.check_and_update_config() installs this, and these tests skip
    # that hook; without it the AOT artifact path cannot tell traces apart.
    vllm_torchtpu._patch_vllm_aot_compile_cache_key()
    backend = FakeTpuBackend()
    tpu_compiler._tpu_backend = backend
    # A FakeExecutable never went through torch, so it cannot come back through
    # torch's bundled-entry deserializer either; it is already the runnable.
    tpu_compiler._deserialize_entry = lambda entry: entry
    CALLS.clear()
    ARG_ORDER.clear()
    ARGS.clear()
    return make_config(splitting_ops), backend


# Keep a report under the pipe buffer: a larger one parks the queue's feeder
# thread until the parent reads it, and the parent is in join() by then.
MAX_REPORT = 32 * 1024


def _child(target, result):
    try:
        target()
    except BaseException:
        result.put(traceback.format_exc()[-MAX_REPORT:])
    else:
        result.put(None)


def in_child(target) -> None:
    """Run a compiling test body in a spawned process.

    Mirrors tests/distributed/tpu_test_utils.py, which is not importable from
    here (tests/ is not a package). ``target`` must be picklable.
    """
    ctx = multiprocessing.get_context("spawn")
    result = ctx.Queue()
    process = ctx.Process(target=_child, args=(target, result))
    process.start()
    try:
        # Half of CI's own pytest --timeout, so this cleanup still runs: its
        # alarm firing inside join() would leave the child alive and pytest
        # unable to exit. terminate() has to be reached on every path.
        process.join(300)
        if process.is_alive():
            raise AssertionError("isolated test timed out")
        if result.empty():
            raise AssertionError(f"isolated test crashed (exit {process.exitcode})")
        failure = result.get()
    finally:
        if process.is_alive():
            process.terminate()
            process.join()
    if failure is not None:
        raise AssertionError(f"isolated test failed:\n{failure}")


def build(cls, config: VllmConfig) -> nn.Module:
    with set_current_vllm_config(config):
        return cls(vllm_config=config, prefix="")


def run(model: nn.Module, config: VllmConfig, num_tokens: int):
    with set_forward_context({}, config):
        return model(torch.zeros(num_tokens, HIDDEN))


def run_xy(model: nn.Module, config: VllmConfig, num_tokens: int):
    with set_forward_context({}, config):
        return model(torch.ones(num_tokens, HIDDEN), 2 * torch.ones(num_tokens, HIDDEN))


def warm(model, config, buckets=BUCKETS, step=run, trace_first=False) -> int:
    """What TPUModelRunner._precompile_backbone does, minus the runner.

    Returns the number of extra traces the ladder needed.
    """
    with set_current_vllm_config(config):
        session = shape_variants.warmup_pass(
            model,
            config,
            buckets,
            partial(step, model, config),
            trace_first=trace_first,
        )
    return session.traces


def _one_graph_when_shape_free(cache_root):
    config, backend = prepare(cache_root)
    model = build(FlatModel, config)
    assert warm(model, config) == 0
    assert backend.compiled == [(bucket, 1) for bucket in BUCKETS]


def test_one_trace_serves_every_bucket_when_shape_free(tmp_path):
    in_child(partial(_one_graph_when_shape_free, str(tmp_path)))


def _guards_say_which_buckets_a_trace_serves(cache_root):
    config, _ = prepare(cache_root)
    model = build(WaveModel, config)
    graphs = []
    original = tpu_compiler.TpuCompilerAdaptor.compile

    def capture(self, graph, *args, **kwargs):
        graphs.append(graph)
        return original(self, graph, *args, **kwargs)

    tpu_compiler.TpuCompilerAdaptor.compile = capture
    try:
        warm(model, config)
    finally:
        tpu_compiler.TpuCompilerAdaptor.compile = original
    env = shape_variants.trace_shape_env(graphs[0])
    assert [
        s for s in (16, 512, 2048, 2049, 4096) if unsupported_reason(env, s) is None
    ] == [16, 512, 2048]


def test_unsupported_reason_reads_the_traces_guards(tmp_path):
    in_child(partial(_guards_say_which_buckets_a_trace_serves, str(tmp_path)))


def _refused_outside_warmup(cache_root):
    config, _ = prepare(cache_root)
    model = build(WaveModel, config)
    try:
        with set_current_vllm_config(config):
            run(model, config, BUCKETS[0])
    except Exception as exc:  # Dynamo wraps whatever the backend raises
        assert "cannot be served by the FX graph" in str(exc)
    else:
        raise AssertionError("a bucket no graph can serve was compiled anyway")


def test_bucket_no_graph_can_serve_is_refused_outside_warmup(tmp_path):
    """A module nothing re-traces must fail loudly, not miscompile."""
    in_child(partial(_refused_outside_warmup, str(tmp_path)))


def _each_bucket_gets_its_own_graph(cache_root):
    config, backend = prepare(cache_root)
    model = build(WaveModel, config)
    warm(model, config)

    # Two traces, one executable per bucket, each with its own structure.
    assert backend.compiled == [(16, 1), (2048, 1), (4096, 2)]

    # The live graph is the last one traced; every bucket still runs the
    # executable built for it, through vLLM's own per-range dispatch.
    CALLS.clear()
    for num_tokens in (4096, 16, 2048, 4096):
        out = run(model, config, num_tokens)
        assert out.shape[0] == num_tokens
    assert CALLS == [(4096, 2), (16, 1), (2048, 1), (4096, 2)]


def test_each_bucket_gets_the_graph_traced_for_it(tmp_path):
    in_child(partial(_each_bucket_gets_its_own_graph, str(tmp_path)))


def _three_tiers_keep_their_structure(cache_root):
    buckets = [16, 2048, 4096, 8192]
    config, backend = prepare(cache_root)
    config.compilation_config.compile_sizes = buckets
    model = build(TieredModel, config)
    assert warm(model, config, buckets) == 2

    assert backend.compiled == [(16, 1), (2048, 1), (4096, 2), (8192, 4)]
    CALLS.clear()
    for num_tokens in buckets:
        assert run(model, config, num_tokens).shape[0] == num_tokens
    assert CALLS == [(16, 1), (2048, 1), (4096, 2), (8192, 4)]


def test_three_tiers_each_keep_their_own_structure(tmp_path):
    """A graph that over-claimed a bucket would serve it the wrong rows."""
    in_child(partial(_three_tiers_keep_their_structure, str(tmp_path)))


def _superset_trace_serves_handed_buckets(cache_root, start):
    if start == "trace_first":
        os.environ.update(
            TPU_PARALLEL_PRECOMPILE="1", TPU_PRECOMPILE_PEER_REPLAY="0", LOCAL_RANK="0"
        )
    config, backend = prepare(cache_root)
    if start == "trace_first":
        vllm_torchtpu._patch_vllm_compile_all_ranges()
    starts = count_starts()
    model = build(ReplicaModel, config)
    assert warm(model, config, step=run_xy, trace_first=start == "trace_first") == 1
    assert sorted(backend.compiled) == [(16, 1), (2048, 1), (4096, 1)]
    if start == "warm":
        # Both graphs come back from their artifacts, which must still name
        # each input for the hand-over to match them.
        torch._dynamo.reset()
        model = build(ReplicaModel, config)
        starts.traced = starts.loaded = 0
        assert warm(model, config, step=run_xy) == 1
        assert (starts.traced, starts.loaded) == (0, 2)

    # The live graph takes y, a size for y and the replica first; the bucket
    # handed to it from the first trace still gets that trace's inputs, in its
    # order. x is ones and y twos, so a pick that swaps them shows.
    ARGS.clear()
    for num_tokens in BUCKETS:
        assert run_xy(model, config, num_tokens).shape[0] == num_tokens
    weight, replica = ((HIDDEN,), 1.0), ((3, HIDDEN), 1.0)
    x, y = [[((n, HIDDEN), value) for n in BUCKETS] for value in (1.0, 2.0)]
    assert [
        [x[0], 16, weight, y[0]],
        [y[1], 2048, replica, x[1], 2048, weight],
        [y[2], 4096, replica, x[2], 4096, weight],
    ] == ARGS, ARGS


@pytest.mark.parametrize("start", ["cold", "warm", "trace_first"])
def test_trace_with_more_weights_serves_handed_buckets(tmp_path, start):
    in_child(partial(_superset_trace_serves_handed_buckets, str(tmp_path), start))


def _subset_trace_cannot_serve_handed_buckets(cache_root):
    config, _ = prepare(cache_root)
    # Biggest first: the small-bucket trace, which lacks the replica, ends live.
    with pytest.raises(Exception, match="but not fewer"):
        warm(build(ReplicaModel, config), config, BUCKETS[::-1], step=run_xy)


def test_trace_with_fewer_weights_cannot_serve_handed_buckets(tmp_path):
    in_child(partial(_subset_trace_cannot_serve_handed_buckets, str(tmp_path)))


_W = (("tensor", "l_self_parameters_weight_"), ("torch.float32", (8,)))
_X = (("tensor", "l_x_"), ("torch.float32", ("?", 8)))
_SIZE = (("size", frozenset({"L['x'].size()[0]"}), "root"), "SymInt")


@pytest.mark.parametrize(
    ("live_weight", "error"),
    [
        (_W, None),
        # The handed graph's weight, under the same name, with another shape.
        ((_W[0], ("torch.float32", (16,))), "inputs differ"),
    ],
)
def test_one_input_handed_graph_gets_its_input_from_a_wider_live_graph(
    monkeypatch, live_weight, error
):
    """A handed graph with one input is called with that input alone, not
    with the input unpacked."""
    graphs = {"handed": (_W,), "live": (_X, _SIZE, live_weight)}
    monkeypatch.setattr(shape_variants, "_inputs", graphs.__getitem__)
    # The exact, permuted and bound checks miss: the live graph is wider.
    signatures = {g: tuple(sig for _, sig in v) for g, v in graphs.items()}
    nones = {g: (None,) * len(v) for g, v in graphs.items()}
    monkeypatch.setattr(shape_variants, "_signature", signatures.__getitem__)
    monkeypatch.setattr(shape_variants, "_symint_sources", nones.__getitem__)
    monkeypatch.setattr(shape_variants, "_symint_exprs", nones.__getitem__)
    session = shape_variants.BucketExecutables()
    session.put(None, "key", "handed", lambda *args: args)
    if error is not None:
        with pytest.raises(shape_variants.ShapeSpecializationError, match=error):
            session.get(None, "key", "live")
        return
    weight = torch.zeros(2, 8)
    (got,) = session.get(None, "key", "live")(torch.ones(4, 8), 4, weight)
    assert got is weight


_HALF = (("size", _SIZE[0][1], "(root//2)"), "SymInt")


@pytest.mark.parametrize(
    ("handed_size", "live", "picks"),
    [
        # The same expression in a root of the same source.
        (_HALF, (_X, _HALF), (0, 1)),
        # Same root, another expression: n // 4 is not n // 2.
        ((("size", _SIZE[0][1], "(root//4)"), "SymInt"), (_X, _HALF), None),
        # Unbacked or in two symbols: no identity, and no position either.
        ((None, "SymInt"), (_X, _HALF, (None, "SymInt")), None),
    ],
)
def test_a_size_matches_only_its_own_expression_by_source(handed_size, live, picks):
    assert shape_variants._pick_inputs((_X, handed_size), live) == picks


def _split_graph_is_refused(cache_root):
    config, _ = prepare(cache_root, splitting_ops=["tpu_shape_variants_test::wave"])
    model = build(WaveModel, config)
    try:
        warm(model, config)
    except Exception as exc:
        assert "TPU_KERNEL_ITER_MODE" in str(exc)
    else:
        raise AssertionError("a split graph handed a bucket over anyway")


def test_split_graph_cannot_hand_buckets_between_traces(tmp_path):
    in_child(partial(_split_graph_is_refused, str(tmp_path)))


def _real_split_inputs_reorder_by_name(cache_root, aot=True):
    config, backend = prepare(
        cache_root, splitting_ops=["tpu_shape_variants_test::split"], aot=aot
    )
    starts = count_starts()
    remembered = []
    remember = shape_variants.remember

    def recording(cache_dir, key, graph, runnable):
        remembered.append((key, shape_variants._input_records(graph)))
        remember(cache_dir, key, graph, runnable)

    shape_variants.remember = recording
    model = build(LiftOrderModel, config)
    assert warm(model, config) == 1

    def described(inputs):
        return [
            (i.name, shape_variants._input_signature(i.value), i.graph_input)
            for i in inputs
        ]

    tokens = ("torch.float32", ("?", HIDDEN))
    weight = ("torch.float32", (HIDDEN,))
    buffer = ("torch.float32", (1, HIDDEN))

    # The subgraph after the split takes the split op's output, an
    # intermediate, and lifts the weight and the buffer: only the lifted
    # inputs are recognised as Dynamo's graph inputs on the real subgraph.
    def lifts_the_weight(inputs):
        return any(shape_variants._input_signature(i.value) == weight for i in inputs)

    def check_inputs():
        after_split = [
            (key, inputs) for key, inputs in remembered if lifts_the_weight(inputs)
        ]
        assert after_split, [described(inputs) for _, inputs in remembered]
        orders = set()
        for key, inputs in after_split:
            by_meta = {shape_variants._input_signature(i.value): i for i in inputs}
            assert not by_meta[tokens].graph_input, (key, described(inputs))
            assert by_meta[weight].graph_input and "scale" in by_meta[weight].name, key
            assert by_meta[buffer].graph_input and "shift" in by_meta[buffer].name, key
            # Without AOT compile the lifted inputs keep their GraphArgs; AOT
            # compile calls the backend after Dynamo has deleted them.
            lifted = (by_meta[weight], by_meta[buffer])
            assert all((i.source is None) == aot for i in lifted), (key, aot)
            size_inputs = [i for i in inputs if isinstance(i.value, torch.SymInt)]
            assert size_inputs and all(i.graph_input for i in size_inputs), key
            orders.add(
                tuple(
                    shape_variants._input_signature(i.value)
                    for i in inputs
                    if shape_variants._input_signature(i.value) in (weight, buffer)
                )
            )
        # The two traces really lift the two in opposite orders.
        assert orders == {(weight, buffer), (buffer, weight)}, orders
        # Every subgraph before the split takes the model's input as a graph
        # input.
        for key, inputs in remembered:
            if lifts_the_weight(inputs):
                continue
            model_input = [
                i for i in inputs if shape_variants._input_signature(i.value) == tokens
            ]
            assert model_input and all(i.graph_input for i in model_input), (
                key,
                described(inputs),
            )

    def check_calls():
        for num_tokens in BUCKETS:
            ARG_ORDER.clear()
            run(model, config, num_tokens)
            assert ARG_ORDER and all(in_order for _, _, in_order in ARG_ORDER), (
                num_tokens,
                ARG_ORDER,
            )

    check_inputs()
    # The one-wave buckets were compiled by the first trace and handed to the
    # second, which takes the weight and the buffer the other way round: the
    # handed-over executable still receives them in its own order.
    assert sorted(backend.compiled) == [
        (16, 0),
        (16, 1),
        (2048, 0),
        (2048, 1),
        (4096, 0),
        (4096, 2),
    ]
    check_calls()
    if not aot:
        return

    # Second start, same cache dir: both traces come back from their AOT
    # artifacts and nothing is compiled. The match by name now reads
    # meta["tensor_dict"] off graphs vLLM rebuilt from those artifacts.
    assert (starts.traced, starts.loaded) == (2, 0)
    torch._dynamo.reset()
    backend.compiled.clear()
    remembered.clear()
    starts.traced = starts.loaded = 0
    model = build(LiftOrderModel, config)
    assert warm(model, config) == 1
    assert backend.compiled == []
    assert (starts.traced, starts.loaded) == (0, 2)
    check_inputs()
    check_calls()


def test_real_split_graph_inputs_reorder_by_name(tmp_path):
    """Through vLLM's piecewise split under AOT compile, where Dynamo has
    already deleted every placeholder's GraphArg: the lifted weight and buffer
    are recognised as graph inputs on the real subgraph and the split op's
    output is not, so two traces that lift the weight and the buffer in
    opposite orders hand a bucket over with the call reordered, on a cold
    start and on a warm start from the AOT artifacts."""
    in_child(partial(_real_split_inputs_reorder_by_name, str(tmp_path)))


def test_real_split_graph_inputs_reorder_by_name_without_aot_compile(tmp_path):
    """The same without AOT compile, where each lifted input still carries its
    GraphArg when vLLM splits the graph, and the GraphArg marks it."""
    in_child(partial(_real_split_inputs_reorder_by_name, str(tmp_path), aot=False))


def _real_split_input_moves_past_an_intermediate(cache_root):
    config, backend = prepare(
        cache_root, splitting_ops=["tpu_shape_variants_test::split"]
    )
    remembered = []
    remember = shape_variants.remember

    def recording(cache_dir, key, graph, runnable):
        remembered.append(shape_variants._input_records(graph))
        remember(cache_dir, key, graph, runnable)

    shape_variants.remember = recording
    model = build(MovePastModel, config)
    assert warm(model, config) == 1

    weight = ("torch.float32", (HIDDEN,))
    tokens = ("torch.float32", ("?", HIDDEN))
    # Whether the weight comes before the split op's output, per subgraph
    # after the split; the two traces put it on opposite sides.
    weight_first = set()
    for inputs in remembered:
        entries = [shape_variants._input_signature(i.value) for i in inputs]
        if weight in entries:
            assert inputs[entries.index(weight)].graph_input
            assert not inputs[entries.index(tokens)].graph_input
            weight_first.add(entries.index(weight) < entries.index(tokens))
    assert weight_first == {True, False}, weight_first
    # The one-wave buckets were compiled by the first trace only and handed
    # to the second, and each executable receives its inputs in its order.
    assert sorted(backend.compiled) == [
        (16, 0),
        (16, 1),
        (2048, 0),
        (2048, 1),
        (4096, 0),
        (4096, 2),
    ]
    for num_tokens in BUCKETS:
        ARG_ORDER.clear()
        run(model, config, num_tokens)
        assert ARG_ORDER and all(in_order for _, _, in_order in ARG_ORDER), (
            num_tokens,
            ARG_ORDER,
        )


def test_real_split_graph_input_moves_past_an_intermediate(tmp_path):
    """Through vLLM's piecewise split: a lifted weight that moves past the
    split op's output between two traces is matched by name, and the
    handed-over bucket's call is reordered rather than refused."""
    in_child(partial(_real_split_input_moves_past_an_intermediate, str(tmp_path)))


@support_torch_compile(dynamic_arg_dims={"x": 0})
class UnprefixedModel(nn.Module):
    """`waves` opaque calls, and no self.prefix, so the compile-prefix patch
    names each instance after its class and its index within the class."""

    def __init__(
        self, *, vllm_config: VllmConfig, prefix: str = "", waves: int = 1
    ) -> None:
        super().__init__()
        self.waves = waves

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for _ in range(self.waves):
            x = WAVE(x)
        return x


def _unprefixed_instances_start(cache_root, first_start):
    # vLLM's own compile cache, not the AOT artifact: an AOT artifact records
    # the compile prefix itself, so a restart would not read it from the patch.
    config, backend = prepare(cache_root, aot=False)
    vllm_torchtpu._patch_vllm_compile_prefix_isolation()
    with set_current_vllm_config(config):
        models = [UnprefixedModel(vllm_config=config, waves=w) for w in (1, 2)]
    for model in models:
        warm(model, config)
    compiled = [(n, model.waves) for model in models for n in BUCKETS]
    assert backend.compiled == (compiled if first_start else [])

    # Each instance runs the executable built from its own graph.
    CALLS.clear()
    for model in models:
        run(model, config, 16)
    assert CALLS == [(16, 1), (16, 2)]
    name = f"{UnprefixedModel.__module__}.{UnprefixedModel.__qualname__}"
    rank_dir = os.path.dirname(config.compilation_config.local_cache_dir)
    assert {f"{name}_0", f"{name}_1"} <= set(os.listdir(rank_dir))


def test_unprefixed_instances_reload_their_own_cache_after_a_restart(tmp_path):
    """Two instances of a class without self.prefix, in two processes on one
    cache root: the second start compiles nothing, and each instance gets its
    own artifacts back under its class name and index."""
    in_child(partial(_unprefixed_instances_start, str(tmp_path), True))
    in_child(partial(_unprefixed_instances_start, str(tmp_path), False))


def _warm_start_reuses_the_cache(cache_root):
    config, backend = prepare(cache_root)
    starts = count_starts()
    assert warm(build(WaveModel, config), config) == 1
    assert backend.compiled == [(16, 1), (2048, 1), (4096, 2)]
    assert (starts.traced, starts.loaded) == (2, 0)  # one trace per group

    # Second start, same cache dir: nothing is compiled, and the ladder still
    # splits at the same bucket -- the first graph must refuse 4096 on the load
    # path too, or it would adopt an executable it cannot call (on TPU:
    # "Donation requested for invalid buffer").
    torch._dynamo.reset()
    backend.compiled.clear()
    model = build(WaveModel, config)
    starts.traced = starts.loaded = 0
    assert warm(model, config) == 1
    assert backend.compiled == []
    # Neither group traced: each came back from the artifact of its own ordinal.
    assert (starts.traced, starts.loaded) == (0, 2)
    CALLS.clear()
    for num_tokens in BUCKETS:
        assert run(model, config, num_tokens).shape[0] == num_tokens
    assert CALLS == [(16, 1), (2048, 1), (4096, 2)]


def test_warm_start_reuses_the_cache_without_compiling(tmp_path):
    in_child(partial(_warm_start_reuses_the_cache, str(tmp_path)))


def _fresh_aot_compile_skips_the_guard_check(cache_root):
    from vllm_torchtpu.compilation import aot_guard_skip

    config, _ = prepare(cache_root)
    aot_guard_skip.patch_aot_guard_skip()
    starts = count_starts()
    model = build(FlatModel, config)
    assert warm(model, config) == 0
    # A cold start: the function comes from aot_compile, not from the cache,
    # and vLLM evaluates no guards for this config.
    assert (starts.traced, starts.loaded) == (1, 0)
    assert not config.compilation_config.dynamic_shapes_config.evaluate_guards
    assert model.aot_compiled_fn._guard_check_enabled is False
    for num_tokens in BUCKETS:
        assert run(model, config, num_tokens).shape[0] == num_tokens


def test_fresh_aot_compile_skips_the_guard_check(tmp_path):
    in_child(partial(_fresh_aot_compile_skips_the_guard_check, str(tmp_path)))


def _session_does_not_outlive_warmup(cache_root):
    config, _ = prepare(cache_root)
    warm(build(FlatModel, config), config)
    assert shape_variants._session is None


def test_nothing_survives_warmup(tmp_path):
    in_child(partial(_session_does_not_outlive_warmup, str(tmp_path)))


def _refused_bucket_never_retraced_raises(cache_root):
    config, _ = prepare(cache_root)
    model = build(WaveModel, config)
    with pytest.raises(shape_variants.ShapeSpecializationError, match="uncompiled"):
        warm(model, config, buckets=[BUCKETS[0]])  # ladder stops before 4096
    with pytest.raises(shape_variants.ShapeSpecializationError, match="never compiled"):
        run(model, config, BUCKETS[-1])  # the poisoned runnable is invoked


def test_a_refused_bucket_nobody_retraced_raises(tmp_path):
    """The _UncompiledRunnable left behind has to raise, not return something
    plausible."""
    in_child(partial(_refused_bucket_never_retraced_raises, str(tmp_path)))


def _warmup_pass_returns_closed_session(cache_root):
    config, _ = prepare(cache_root)
    model = build(WaveModel, config)
    with set_current_vllm_config(config):
        session = shape_variants.warmup_pass(
            model, config, BUCKETS, partial(run, model, config)
        )
    assert isinstance(session, shape_variants.BucketExecutables)
    assert session.traces == 1
    assert session.refused == set()
    assert len(session._runnables) == len(BUCKETS)
    assert shape_variants._session is None


def test_warmup_pass_returns_closed_session(tmp_path):
    """warmup_pass returns the populated BucketExecutables after closing the session."""
    in_child(partial(_warmup_pass_returns_closed_session, str(tmp_path)))


def test_warmup_scope_survives_a_failure():
    """A failed warmup must not leave the session pinned for the next one."""
    with (
        pytest.raises(RuntimeError),
        shape_variants.warmup(),
        shape_variants.trace_only(),
    ):
        raise RuntimeError("boom")
    assert shape_variants._session is None
    assert shape_variants._deferred is None


def test_in_warmup_holds_only_inside_the_warmup():
    assert not shape_variants.in_warmup()
    with shape_variants.warmup():
        assert shape_variants.in_warmup()
    assert not shape_variants.in_warmup()


def test_a_guard_the_range_cannot_express_still_refuses():
    """The guard list is read, not just var_to_range.

    Dynamo folds most guards into the ranges, so a test driving the real
    pipeline cannot tell the two apart; this one can.
    """
    symbol = sympy.Symbol("s0", positive=True, integer=True)
    env = SimpleNamespace(
        var_to_range={symbol: ValueRanges(2, 8192)},
        guards=[SimpleNamespace(expr=sympy.Eq(sympy.Mod(symbol, 3), 0))],
    )

    assert unsupported_reason(env, 2049) is None  # 2049 % 3 == 0, holds
    assert unsupported_reason(env, 2048) is not None  # provably violated


def test_env_override_keeps_the_mega_artifact_off():
    """It is inductor-only on the load side; see the commit for why."""
    with patch.dict(os.environ, clear=False) as env:
        env.pop("VLLM_USE_MEGA_AOT_ARTIFACT", None)
        importlib.reload(vllm_torchtpu.env_override)

        assert os.environ["VLLM_USE_MEGA_AOT_ARTIFACT"] == "0"
        # The write only means something while vLLM still reads this name.
        assert "VLLM_USE_MEGA_AOT_ARTIFACT" in vllm.envs.environment_variables
        assert vllm.envs.VLLM_USE_MEGA_AOT_ARTIFACT is False


@pytest.mark.parametrize("field", ["guards", "expr"])
def test_missing_guard_field_cannot_accept_a_bucket(field):
    symbol = sympy.Symbol("s0", integer=True)
    guard = SimpleNamespace(expr=sympy.Eq(sympy.Mod(symbol, 3), 0))
    env = SimpleNamespace(var_to_range={symbol: ValueRanges(2, 8192)}, guards=[guard])
    delattr(env if field == "guards" else guard, field)
    with pytest.raises(AttributeError, match=field):
        unsupported_reason(env, 2048)


def _trace_first_compiles_after_every_trace(cache_root):
    os.environ.update(
        TPU_PARALLEL_PRECOMPILE="1",
        TPU_PRECOMPILE_BIGGEST_FIRST="1",
        TPU_PRECOMPILE_PEER_REPLAY="0",
        LOCAL_RANK="0",
    )
    buckets = [16, 2048, 4096, 8192]
    config, backend = prepare(cache_root)
    config.compilation_config.compile_sizes = buckets
    vllm_torchtpu._patch_vllm_compile_all_ranges()
    model = build(TieredModel, config)

    retraces = 0
    with set_current_vllm_config(config), shape_variants.warmup() as tracked:
        with shape_variants.trace_only() as deferred:
            for num_tokens in buckets:
                if tracked.needs_retrace(num_tokens):
                    shape_variants.retrace(model, config)
                    retraces += 1
                # The warmup forward runs the placeholder: right shape, zeros.
                out = run(model, config, num_tokens)
                assert out.shape == (num_tokens, HIDDEN)
            assert not tracked.refused
        # Every trace exists before anything compiles.
        assert retraces == 2
        assert backend.compiled == []
        deferred.compile()

    # One compile per bucket, biggest first, each with its own trace's structure.
    assert backend.compiled == [(8192, 4), (4096, 2), (2048, 1), (16, 1)]
    CALLS.clear()
    for num_tokens in buckets:
        assert run(model, config, num_tokens).shape[0] == num_tokens
    assert CALLS == [(16, 1), (2048, 1), (4096, 2), (8192, 4)]


def test_trace_first_compiles_every_bucket_once_after_all_traces(tmp_path):
    """TPU_PRECOMPILE_TRACE_FIRST: the same executables as the serial ladder,
    built in one pass once every bucket group has been traced."""
    in_child(partial(_trace_first_compiles_after_every_trace, str(tmp_path)))


def _trace_first_compiles_every_subgraph_across_traces(cache_root):
    os.environ.update(
        TPU_PARALLEL_PRECOMPILE="1",
        TPU_PRECOMPILE_BIGGEST_FIRST="1",
        TPU_PRECOMPILE_PEER_REPLAY="0",
        LOCAL_RANK="0",
    )
    config, backend = prepare(
        cache_root, splitting_ops=["tpu_shape_variants_test::split"]
    )
    vllm_torchtpu._patch_vllm_compile_all_ranges()
    model = build(SplitWaveModel, config)

    retraces = 0
    with set_current_vllm_config(config), shape_variants.warmup() as tracked:
        with shape_variants.trace_only() as deferred:
            for num_tokens in BUCKETS:
                if tracked.needs_retrace(num_tokens):
                    shape_variants.retrace(model, config)
                    retraces += 1
                out = run(model, config, num_tokens)
                assert out.shape == (num_tokens, HIDDEN)
            assert not tracked.refused
        assert retraces == 1
        assert backend.compiled == []
        deferred.compile()

    # Subgraph 0 has 0 waves; subgraph 1 has 1 wave up to 2048 and 2 at 4096.
    assert backend.compiled == [
        (4096, 0),
        (4096, 2),
        (2048, 0),
        (2048, 1),
        (16, 0),
        (16, 1),
    ]
    CALLS.clear()
    for num_tokens in BUCKETS:
        assert run(model, config, num_tokens).shape[0] == num_tokens
    assert CALLS == [(16, 0), (16, 1), (2048, 0), (2048, 1), (4096, 0), (4096, 2)]

    # Repeat session on a fresh model: no stale accepted/refused state carries over.
    backend.compiled.clear()
    flat = build(FlatModel, config)
    with set_current_vllm_config(config), shape_variants.warmup() as tracked:
        with shape_variants.trace_only() as deferred:
            for num_tokens in BUCKETS[:2]:
                run(flat, config, num_tokens)
            assert not tracked.refused
        deferred.compile()
    assert backend.compiled == [(4096, 1), (2048, 1), (16, 1)]


def test_trace_first_splits_each_subgraph_across_traces(tmp_path):
    """DeferredTraces.accepted is keyed by (piecewise_compile_index, size), so
    splitting_ops subgraphs do not mask one another across or within traces."""
    in_child(partial(_trace_first_compiles_every_subgraph_across_traces, str(tmp_path)))


@pytest.mark.parametrize(
    "trace_first, parallel, mega_aot, expected_error",
    [
        ("1", "0", "0", "TPU_PARALLEL_PRECOMPILE=1"),
        ("1", "1", "1", "VLLM_USE_MEGA_AOT_ARTIFACT"),
        ("0", "0", "1", None),
        ("1", "1", "0", None),
    ],
)
def test_precompile_backbone_trace_first_env_guards(
    monkeypatch, trace_first, parallel, mega_aot, expected_error
):
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    monkeypatch.setenv("TPU_PRECOMPILE_TRACE_FIRST", trace_first)
    monkeypatch.setenv("TPU_PARALLEL_PRECOMPILE", parallel)
    monkeypatch.setenv("VLLM_USE_MEGA_AOT_ARTIFACT", mega_aot)
    compiled_batches = []
    monkeypatch.setattr(shape_variants, "_deferred_compiler", compiled_batches.append)

    dummy_runs = []
    runner = SimpleNamespace(
        num_tokens_paddings=[16, 32],
        model=None,
        vllm_config=None,
        _pp_handoff=None,
        pcp_manager=None,
        _backbone_dummy_runs=dummy_runs.append,
    )
    runner._backbone_token_paddings = TPUModelRunner._backbone_token_paddings.__get__(
        runner
    )
    if expected_error is not None:
        with pytest.raises(ValueError, match=expected_error):
            TPUModelRunner._precompile_backbone(runner)
        assert dummy_runs == []
    else:
        TPUModelRunner._precompile_backbone(runner)
        if trace_first == "1":
            assert dummy_runs == [16, 32, 16, 32]
            assert compiled_batches == [[]]
        else:
            assert dummy_runs == [16, 32]
            assert compiled_batches == []


# What Dynamo left on a stub graph's placeholder (see _stub_graph).
GRAPHARG = "grapharg"
TENSOR_DICT = "tensor_dict"


def _stub_graph(order, metas=None, marks=None):
    """A GraphModule whose placeholders carry the given names and metas.

    ``marks`` says what Dynamo left on each placeholder: ``GRAPHARG``, a
    GraphArg read from a source of the placeholder's own name, as a lifted
    buffer or weight has when vLLM compiles without AOT compile; a ``Source``,
    a GraphArg read from that source; ``TENSOR_DICT``, only the attributes
    Dynamo records on a lifted tensor, as on an AOT-compiled graph. A
    placeholder ``marks`` leaves out carries nothing, as a split subgraph's
    intermediate. Without ``marks``, every placeholder is a ``GRAPHARG``.
    """
    if metas is None:
        metas = {
            "hidden_states": torch.empty(4, HIDDEN, dtype=torch.bfloat16),
            "gate_weight": torch.empty(HIDDEN, 2, dtype=torch.bfloat16),
            "dp_metadata": torch.empty(3, dtype=torch.int32),
        }
    if marks is None:
        marks = dict.fromkeys(order, GRAPHARG)
    graph = fx.Graph()
    nodes = []
    for name in order:
        node = graph.placeholder(name)
        node.meta["val"] = metas[name]
        mark = marks.get(name)
        if mark == TENSOR_DICT:
            node.meta["tensor_dict"] = {}
        elif mark is not None:
            source = LocalSource(name) if mark == GRAPHARG else mark
            node.meta["grapharg"] = SimpleNamespace(source=source)
        nodes.append(node)
    graph.output(tuple(nodes))
    return fx.GraphModule(nn.Module(), graph)


STORED_ORDER = ["hidden_states", "gate_weight", "dp_metadata"]


def test_handover_reorders_a_permuted_input_list():
    session = shape_variants.BucketExecutables()
    received = []
    session.put("dir", "key", _stub_graph(STORED_ORDER), lambda *a: received.append(a))

    runnable = session.get(
        "dir", "key", _stub_graph(["hidden_states", "dp_metadata", "gate_weight"])
    )
    runnable("hidden", "meta", "gate")  # this trace's order
    assert received == [("hidden", "gate", "meta")]  # the executable's order


def test_handover_reorders_a_three_cycle_of_inputs():
    # A swap is its own inverse, so it cannot tell the permutation from its
    # inverse; a 3-cycle can. Applied the wrong way round, the executable
    # would receive ("gate", "meta", "hidden").
    current = ["dp_metadata", "hidden_states", "gate_weight"]
    # Where each stored input sits in this trace's call.
    perm = shape_variants._input_permutation(
        shape_variants._input_records(_stub_graph(STORED_ORDER)),
        shape_variants._input_records(_stub_graph(current)),
    )
    assert perm == [1, 2, 0]

    session = shape_variants.BucketExecutables()
    received = []
    session.put("dir", "key", _stub_graph(STORED_ORDER), lambda *a: received.append(a))
    runnable = session.get("dir", "key", _stub_graph(current))
    runnable("meta", "hidden", "gate")  # this trace's order
    assert received == [("hidden", "gate", "meta")]  # the executable's order


def test_handover_of_an_identical_input_list_returns_the_runnable():
    session = shape_variants.BucketExecutables()
    compiled = lambda *args: args  # noqa: E731
    session.put("dir", "key", _stub_graph(STORED_ORDER), compiled)
    assert session.get("dir", "key", _stub_graph(STORED_ORDER)) is compiled


def test_handover_reorders_equal_type_inputs_by_name():
    metas = {
        "gate_weight": torch.empty(1, dtype=torch.int32),
        "dp_metadata": torch.empty(1, dtype=torch.int32),
    }
    session = shape_variants.BucketExecutables()
    received = []
    session.put(
        "dir", "key", _stub_graph(list(metas), metas), lambda *a: received.append(a)
    )
    runnable = session.get(
        "dir", "key", _stub_graph(["dp_metadata", "gate_weight"], metas)
    )
    runnable("metadata", "weight")
    assert received == [("weight", "metadata")]


def test_handover_of_renamed_inputs_matches_by_position():
    renamed = {
        "hidden": torch.empty(4, HIDDEN, dtype=torch.bfloat16),
        "gate": torch.empty(HIDDEN, 2, dtype=torch.bfloat16),
        "meta": torch.empty(3, dtype=torch.int32),
    }
    session = shape_variants.BucketExecutables()
    compiled = lambda *args: args  # noqa: E731
    session.put("dir", "key", _stub_graph(STORED_ORDER), compiled)
    assert session.get("dir", "key", _stub_graph(list(renamed), renamed)) is compiled


def test_handover_of_renamed_inputs_refuses_a_positional_mismatch():
    renamed = {
        "hidden": torch.empty(4, HIDDEN, dtype=torch.bfloat16),
        "meta": torch.empty(3, dtype=torch.int32),
        "gate": torch.empty(HIDDEN, 2, dtype=torch.bfloat16),
    }
    session = shape_variants.BucketExecutables()
    session.put("dir", "key", _stub_graph(STORED_ORDER), lambda *a: a)
    with pytest.raises(shape_variants.ShapeSpecializationError) as info:
        session.get("dir", "key", _stub_graph(list(renamed), renamed))

    message = str(info.value)
    assert "TPU_KERNEL_ITER_MODE" in message
    # Both traces take the same dtypes and shapes, so no input is only in
    # one of them; the refusal names where the two lists part instead.
    assert "Only in the earlier trace: nothing. Only in this one: nothing" in message
    assert (
        "Same dtypes and shapes, first positions that differ "
        "(earlier trace vs this one): "
        f"0: hidden_states ('torch.bfloat16', (4, {HIDDEN})) from L['hidden_states'] "
        f"vs hidden ('torch.bfloat16', (4, {HIDDEN})) from L['hidden']; "
        f"1: gate_weight ('torch.bfloat16', ({HIDDEN}, 2)) from L['gate_weight'] "
        "vs meta ('torch.int32', (3,)) from L['meta']; "
        "2: dp_metadata ('torch.int32', (3,)) from L['dp_metadata'] "
        f"vs gate ('torch.bfloat16', ({HIDDEN}, 2)) from L['gate']"
    ) in message


def test_handover_refuses_a_positional_call_once_named_inputs_moved():
    """One named input was renamed, so the inputs cannot all be matched by
    name, and two others of equal dtype and shape swapped places. Every
    dtype and shape still agrees by position, but a call by position would
    hand each of the two the other's argument, so the bucket is refused."""
    metas = {
        "l_self_weight_": torch.empty(HIDDEN, 2, dtype=torch.bfloat16),
        "l_self_alias_": torch.empty(HIDDEN, 2, dtype=torch.bfloat16),
        "l_self_gate_": torch.empty(4, HIDDEN, dtype=torch.bfloat16),
        "l_self_up_": torch.empty(4, HIDDEN, dtype=torch.bfloat16),
    }
    session = shape_variants.BucketExecutables()
    stored = _stub_graph(["l_self_weight_", "l_self_gate_", "l_self_up_"], metas)
    session.put("dir", "key", stored, lambda *a: a)
    current = _stub_graph(["l_self_alias_", "l_self_up_", "l_self_gate_"], metas)
    with pytest.raises(shape_variants.ShapeSpecializationError) as info:
        session.get("dir", "key", current)

    assert (
        f"1: l_self_gate_ ('torch.bfloat16', (4, {HIDDEN})) from L['l_self_gate_'] "
        f"vs l_self_up_ ('torch.bfloat16', (4, {HIDDEN})) from L['l_self_up_']"
    ) in str(info.value)


def test_handover_refuses_an_input_whose_shape_changed():
    session = shape_variants.BucketExecutables()
    session.put("dir", "key", _stub_graph(STORED_ORDER), lambda *a: a)
    changed = {
        "hidden_states": torch.empty(4, HIDDEN, dtype=torch.bfloat16),
        "gate_weight": torch.empty(HIDDEN, 4, dtype=torch.bfloat16),  # wider
        "dp_metadata": torch.empty(3, dtype=torch.int32),
    }
    with pytest.raises(shape_variants.ShapeSpecializationError, match="gate_weight"):
        session.get(
            "dir",
            "key",
            _stub_graph(["hidden_states", "dp_metadata", "gate_weight"], changed),
        )


@pytest.mark.parametrize(
    "order",
    [
        ["hidden_states", "router_bias", "dp_metadata"],  # a different input
        ["hidden_states", "gate_weight"],  # a missing input
    ],
)
def test_handover_refuses_a_different_input_set(order):
    session = shape_variants.BucketExecutables()
    session.put("dir", "key", _stub_graph(STORED_ORDER), lambda *a: a)
    metas = {
        "hidden_states": torch.empty(4, HIDDEN, dtype=torch.bfloat16),
        "gate_weight": torch.empty(HIDDEN, 2, dtype=torch.bfloat16),
        "router_bias": torch.empty(2, dtype=torch.bfloat16),
        "dp_metadata": torch.empty(3, dtype=torch.int32),
    }
    with pytest.raises(
        shape_variants.ShapeSpecializationError, match="TPU_KERNEL_ITER_MODE"
    ):
        session.get("dir", "key", _stub_graph(order, metas))


def test_handover_matches_intermediates_by_position_not_by_name():
    """A split subgraph's intermediates are named after the parent graph's node,
    in creation order. Two traces that create the same two values in opposite
    order give them each other's names while the subgraph still takes them in
    the same order, so a match by name would swap them."""
    metas = {
        "getitem_7": torch.empty(4, HIDDEN, dtype=torch.bfloat16),
        "getitem_8": torch.empty(4, HIDDEN, dtype=torch.bfloat16),
    }
    session = shape_variants.BucketExecutables()
    compiled = lambda *args: args  # noqa: E731
    stored = _stub_graph(["getitem_7", "getitem_8"], metas, marks={})
    session.put("dir", "key", stored, compiled)
    current = _stub_graph(["getitem_8", "getitem_7"], metas, marks={})
    assert session.get("dir", "key", current) is compiled


def test_handover_serves_renumbered_intermediates_of_different_shapes():
    """Same renumbering with different shapes: the inputs still match by
    position, as on main, so the bucket is handed over, not refused."""
    stored_metas = {
        "getitem_7": torch.empty(4, HIDDEN, dtype=torch.bfloat16),
        "getitem_8": torch.empty(3, dtype=torch.int32),
    }
    current_metas = {
        "getitem_8": torch.empty(4, HIDDEN, dtype=torch.bfloat16),
        "getitem_7": torch.empty(3, dtype=torch.int32),
    }
    session = shape_variants.BucketExecutables()
    compiled = lambda *args: args  # noqa: E731
    order = ["getitem_7", "getitem_8"]
    session.put("dir", "key", _stub_graph(order, stored_metas, {}), compiled)
    renumbered = _stub_graph(["getitem_8", "getitem_7"], current_metas, {})
    assert session.get("dir", "key", renumbered) is compiled


def test_handover_reorders_graph_inputs_around_positional_intermediates():
    """Named graph inputs move by name; the intermediate keeps its position."""
    metas = {
        "l_self_weight_": torch.empty(HIDDEN, 2, dtype=torch.bfloat16),
        "l_self_bias_": torch.empty(2, dtype=torch.bfloat16),
        "getitem_3": torch.empty(4, HIDDEN, dtype=torch.bfloat16),
    }
    named = dict.fromkeys(["l_self_weight_", "l_self_bias_"], GRAPHARG)

    session = shape_variants.BucketExecutables()
    received = []
    stored = _stub_graph(["getitem_3", "l_self_weight_", "l_self_bias_"], metas, named)
    session.put("dir", "key", stored, lambda *a: received.append(a))
    current = _stub_graph(["getitem_3", "l_self_bias_", "l_self_weight_"], metas, named)
    runnable = session.get("dir", "key", current)
    runnable("x", "bias", "weight")
    assert received == [("x", "weight", "bias")]


def test_handover_refuses_named_inputs_moved_beside_a_changed_intermediate():
    """The named graph inputs swap places while the intermediate keeps its
    position but changes shape. Matching the named inputs by name alone would
    hand the stored executable an intermediate it was not compiled for, so
    the bucket is refused."""
    stored_metas = {
        "l_self_weight_": torch.empty(HIDDEN, 2, dtype=torch.bfloat16),
        "l_self_bias_": torch.empty(2, dtype=torch.bfloat16),
        "getitem_3": torch.empty(4, HIDDEN, dtype=torch.bfloat16),
    }
    current_metas = {
        **stored_metas,
        "getitem_3": torch.empty(4, 2 * HIDDEN, dtype=torch.bfloat16),
    }

    named = dict.fromkeys(["l_self_weight_", "l_self_bias_"], GRAPHARG)

    session = shape_variants.BucketExecutables()
    stored_order = ["getitem_3", "l_self_weight_", "l_self_bias_"]
    stored = _stub_graph(stored_order, stored_metas, named)
    session.put("dir", "key", stored, lambda *a: a)
    current_order = ["getitem_3", "l_self_bias_", "l_self_weight_"]
    current = _stub_graph(current_order, current_metas, named)
    with pytest.raises(shape_variants.ShapeSpecializationError, match="getitem_3"):
        session.get("dir", "key", current)


@pytest.mark.parametrize(
    "weight_shape", [(HIDDEN, 2), (4, HIDDEN)], ids=["own_shape", "its_shape"]
)
def test_handover_reorders_a_named_input_moved_past_an_intermediate(weight_shape):
    """split_module orders a subgraph's placeholders by first use, so in
    another trace a lifted weight can sit on the other side of an
    intermediate. The weight is matched by name wherever it sits, whether
    its dtype and shape differ from the intermediate's (by position, a
    refusal) or equal them (by position, the two swapped)."""
    metas = {
        "getitem_3": torch.empty(4, HIDDEN, dtype=torch.bfloat16),
        "l_self_weight_": torch.empty(*weight_shape, dtype=torch.bfloat16),
        "l_self_bias_": torch.empty(2, dtype=torch.bfloat16),
    }
    named = dict.fromkeys(["l_self_weight_", "l_self_bias_"], GRAPHARG)
    session = shape_variants.BucketExecutables()
    received = []
    stored = _stub_graph(["getitem_3", "l_self_weight_", "l_self_bias_"], metas, named)
    session.put("dir", "key", stored, lambda *a: received.append(a))
    current = _stub_graph(["l_self_weight_", "getitem_3", "l_self_bias_"], metas, named)
    session.get("dir", "key", current)("weight", "x", "bias")
    assert received == [("x", "weight", "bias")]


def test_handover_pairs_intermediates_in_their_order_around_a_moved_input():
    """Intermediates are paired in their relative order, by dtype and shape,
    not by name: the second trace renumbered them, so getitem_7 and getitem_8
    swapped names, and the weight moved in front of both."""
    stored_metas = {
        "getitem_7": torch.empty(4, HIDDEN, dtype=torch.bfloat16),
        "l_self_weight_": torch.empty(HIDDEN, 2, dtype=torch.bfloat16),
        "getitem_8": torch.empty(3, dtype=torch.int32),
    }
    current_metas = {
        **stored_metas,
        "getitem_8": torch.empty(4, HIDDEN, dtype=torch.bfloat16),
        "getitem_7": torch.empty(3, dtype=torch.int32),
    }
    named = {"l_self_weight_": GRAPHARG}
    session = shape_variants.BucketExecutables()
    received = []
    stored_order = ["getitem_7", "l_self_weight_", "getitem_8"]
    stored = _stub_graph(stored_order, stored_metas, named)
    session.put("dir", "key", stored, lambda *a: received.append(a))
    current_order = ["l_self_weight_", "getitem_8", "getitem_7"]
    current = _stub_graph(current_order, current_metas, named)
    session.get("dir", "key", current)("weight", "x", "meta")
    assert received == [("x", "weight", "meta")]


def test_handover_refuses_moved_intermediates_that_cannot_be_told_apart():
    """The weight moved in front of two intermediates of the same dtype and
    shape. Their names are renumbered per trace, so nothing says whether they
    kept their order or swapped; pairing them in order would be a guess that
    serves wrong results when it is wrong, so the bucket is refused."""
    metas = {
        "getitem_7": torch.empty(4, HIDDEN, dtype=torch.bfloat16),
        "getitem_8": torch.empty(4, HIDDEN, dtype=torch.bfloat16),
        "l_self_weight_": torch.empty(HIDDEN, 2, dtype=torch.bfloat16),
    }
    named = {"l_self_weight_": GRAPHARG}
    session = shape_variants.BucketExecutables()
    stored = _stub_graph(["getitem_7", "getitem_8", "l_self_weight_"], metas, named)
    session.put("dir", "key", stored, lambda *a: a)
    current = _stub_graph(["l_self_weight_", "getitem_7", "getitem_8"], metas, named)
    with pytest.raises(shape_variants.ShapeSpecializationError) as info:
        session.get("dir", "key", current)

    assert (
        "Named inputs moved, and 2 intermediates share dtype and shape "
        f"('torch.bfloat16', (4, {HIDDEN})), so they cannot be told apart: "
        "getitem_7, getitem_8 in the earlier trace"
    ) in str(info.value)


def test_handover_refuses_named_inputs_swapped_around_equal_intermediates():
    """Two named inputs swapped their slots while ten intermediates of the same
    dtype and shape stayed where they were. Any two of those could have
    swapped in place as well, and nothing in either trace would show it.
    Main matches by position and refuses this bucket, so a reordered call
    would be a guess main never makes: refused too, and the message counts
    the names it leaves out."""
    intermediates = [f"getitem_{k}" for k in range(10)]
    metas = {
        "l_self_a_": torch.empty(4, HIDDEN, dtype=torch.bfloat16),
        "l_self_b_": torch.empty(4, 2 * HIDDEN, dtype=torch.bfloat16),
        **{name: torch.empty(4, HIDDEN, dtype=torch.float32) for name in intermediates},
    }
    named = dict.fromkeys(["l_self_a_", "l_self_b_"], GRAPHARG)
    session = shape_variants.BucketExecutables()
    stored_order = ["l_self_a_", *intermediates[:5], "l_self_b_", *intermediates[5:]]
    session.put("dir", "key", _stub_graph(stored_order, metas, named), lambda *a: a)
    current_order = ["l_self_b_", *intermediates[:5], "l_self_a_", *intermediates[5:]]
    with pytest.raises(shape_variants.ShapeSpecializationError) as info:
        session.get("dir", "key", _stub_graph(current_order, metas, named))

    message = str(info.value)
    assert (
        "Named inputs moved, and 10 intermediates share dtype and shape "
        f"('torch.float32', (4, {HIDDEN}))"
    ) in message
    assert "getitem_7 ... 2 more in the earlier trace" in message


def test_handover_refusal_blames_moved_inputs_only_when_some_moved():
    """Equal intermediates with every named input in its place, refused because
    one intermediate changed shape: the refusal names that intermediate and
    does not claim that named inputs moved."""
    stored_metas = {
        "getitem_7": torch.empty(4, HIDDEN, dtype=torch.bfloat16),
        "getitem_8": torch.empty(4, HIDDEN, dtype=torch.bfloat16),
        "l_self_weight_": torch.empty(HIDDEN, 2, dtype=torch.bfloat16),
    }
    current_metas = {
        **stored_metas,
        "getitem_8": torch.empty(4, 2 * HIDDEN, dtype=torch.bfloat16),
    }
    named = {"l_self_weight_": GRAPHARG}
    order = ["getitem_7", "getitem_8", "l_self_weight_"]
    session = shape_variants.BucketExecutables()
    session.put("dir", "key", _stub_graph(order, stored_metas, named), lambda *a: a)
    with pytest.raises(shape_variants.ShapeSpecializationError) as info:
        session.get("dir", "key", _stub_graph(order, current_metas, named))

    message = str(info.value)
    assert "Named, earlier trace: getitem_8" in message
    assert "Named inputs moved" not in message


def test_handover_serves_equal_intermediates_when_nothing_moved():
    """Intermediates of the same dtype and shape with every named input in its
    place: the call stands as it is, as on main."""
    metas = {
        "getitem_7": torch.empty(4, HIDDEN, dtype=torch.bfloat16),
        "getitem_8": torch.empty(4, HIDDEN, dtype=torch.bfloat16),
        "l_self_weight_": torch.empty(HIDDEN, 2, dtype=torch.bfloat16),
    }
    named = {"l_self_weight_": GRAPHARG}
    session = shape_variants.BucketExecutables()
    compiled = lambda *args: args  # noqa: E731
    order = ["getitem_7", "l_self_weight_", "getitem_8"]
    session.put("dir", "key", _stub_graph(order, metas, named), compiled)
    assert session.get("dir", "key", _stub_graph(order, metas, named)) is compiled


def test_handover_refuses_a_named_input_where_the_other_trace_has_an_intermediate():
    """The weight was renamed, so nothing matches it by name, and it moved past
    an intermediate of its own dtype and shape. By position the dtypes and
    shapes agree, but a call by position would hand the executable the
    intermediate for the weight, so the bucket is refused."""
    metas = {
        "getitem_3": torch.empty(3, dtype=torch.int32),
        "l_self_weight_": torch.empty(3, dtype=torch.int32),
        "l_self_alias_": torch.empty(3, dtype=torch.int32),
    }
    session = shape_variants.BucketExecutables()
    stored = _stub_graph(
        ["getitem_3", "l_self_weight_"], metas, {"l_self_weight_": GRAPHARG}
    )
    session.put("dir", "key", stored, lambda *a: a)
    current = _stub_graph(
        ["l_self_alias_", "getitem_3"], metas, {"l_self_alias_": GRAPHARG}
    )
    with pytest.raises(shape_variants.ShapeSpecializationError, match="getitem_3"):
        session.get("dir", "key", current)


def test_handover_reorders_graph_inputs_that_carry_no_grapharg():
    """The graphs vLLM compiles carry no GraphArg: a tensor input is known by
    the tensor_dict Dynamo records on it, an int input by being the size
    symbol it is named after."""
    env = ShapeEnv()
    size = _token_symint(env, POSITIONS_SIZE)
    metas = {
        "l_self_weight_": torch.empty(HIDDEN, 2, dtype=torch.bfloat16),
        "l_self_bias_": torch.empty(2, dtype=torch.bfloat16),
        str(size.node.expr): size,
    }
    # The size symbol carries no mark: it is recognised by its own name.
    lifted = dict.fromkeys(["l_self_weight_", "l_self_bias_"], TENSOR_DICT)

    symbol = str(size.node.expr)
    session = shape_variants.BucketExecutables()
    received = []
    stored = _stub_graph([symbol, "l_self_weight_", "l_self_bias_"], metas, lifted)
    assert all(i.graph_input for i in shape_variants._input_records(stored))
    session.put("dir", "key", stored, lambda *a: received.append(a))
    current = _stub_graph([symbol, "l_self_bias_", "l_self_weight_"], metas, lifted)
    runnable = session.get("dir", "key", current)
    runnable(4, "bias", "weight")
    assert received == [(4, "weight", "bias")]


# Two named weights of one dtype and shape, which only their names tell apart.
SWAPPABLE = dict.fromkeys(["l_self_a_", "l_self_b_"], GRAPHARG)


def _sized_trace(order, size):
    """A stub graph taking the two swappable weights and ``size``: as the
    placeholder ``n``, an intermediate, or under its symbol's own name, a
    graph input."""
    metas = {
        "l_self_a_": torch.empty(HIDDEN, 2, dtype=torch.bfloat16),
        "l_self_b_": torch.empty(HIDDEN, 2, dtype=torch.bfloat16),
        "n": size,
        str(size.node.expr): size,
    }
    return _stub_graph(order, metas, SWAPPABLE)


def _handed_over(stored, current, size=None):
    session = shape_variants.BucketExecutables()
    received = []
    session.put("dir", "key", stored, lambda *a: received.append(a))
    return session.get("dir", "key", current, size=size), received


def test_handover_refuses_a_sourced_size_against_an_unsourced_one():
    """A size read from a source is not paired with one that has none (an
    unbacked size, or one with no single sourced root), wherever it sits:
    main refuses that pair, and the two can differ at run time."""
    order = ["l_self_a_", "n", "l_self_b_"]
    sourced = _token_symint(ShapeEnv(), POSITIONS_SIZE)
    unbacked = ShapeEnv().create_unbacked_symint()
    for stored, current in ((sourced, unbacked), (unbacked, sourced)):
        for size in (None, 4):
            with pytest.raises(
                shape_variants.ShapeSpecializationError, match="inputs differ"
            ):
                _handed_over(
                    _sized_trace(order, stored), _sized_trace(order, current), size
                )
    # Two sizes without a source agree, as on main.
    compiled = lambda *args: args  # noqa: E731
    session = shape_variants.BucketExecutables()
    session.put("dir", "key", _sized_trace(order, unbacked), compiled)
    other = ShapeEnv().create_unbacked_symint()
    assert session.get("dir", "key", _sized_trace(order, other)) is compiled


def test_handover_refuses_a_dropped_size_while_named_inputs_swap():
    """Binding a dropped size to the bucket matches the other inputs by
    position, so it does not apply once two named inputs of one dtype and
    shape swapped."""
    size = _token_symint(ShapeEnv(), POSITIONS_SIZE)
    stored = _sized_trace(["n", "l_self_a_", "l_self_b_"], size)
    pinned = _sized_trace(["l_self_b_", "l_self_a_"], size)
    with pytest.raises(shape_variants.ShapeSpecializationError, match="inputs differ"):
        _handed_over(stored, pinned, size=4)
    # With the two in their order, the dropped size is bound to the bucket.
    runnable, received = _handed_over(
        stored, _sized_trace(["l_self_a_", "l_self_b_"], size), size=4
    )
    runnable("a", "b")
    assert received == [(4, "a", "b")]


def test_handover_refuses_a_moved_size_while_named_inputs_swap():
    """Permuting SymInts by their source also matches the other inputs by
    position. Here the size is a graph input in one trace and an
    intermediate in the other, so the match by name does not apply, and the
    two named inputs swapped."""
    size = _token_symint(ShapeEnv(), POSITIONS_SIZE)
    stored = _sized_trace([str(size.node.expr), "l_self_a_", "l_self_b_"], size)
    with pytest.raises(shape_variants.ShapeSpecializationError, match="inputs differ"):
        _handed_over(stored, _sized_trace(["l_self_b_", "l_self_a_", "n"], size))
    # With the two in their order, the size is permuted by its source.
    runnable, received = _handed_over(
        stored, _sized_trace(["l_self_a_", "l_self_b_", "n"], size)
    )
    runnable("a", "b", 4)
    assert received == [(4, "a", "b")]


def test_handover_by_name_checks_the_source_of_a_moved_size():
    """Named inputs reordered around a size that moved: the size is paired
    in its order among the intermediates, and the pair must read one
    source in both traces."""
    stored = _sized_trace(
        ["n", "l_self_a_", "l_self_b_"], _token_symint(ShapeEnv(), POSITIONS_SIZE)
    )
    order = ["l_self_b_", "l_self_a_", "n"]
    runnable, received = _handed_over(
        stored, _sized_trace(order, _token_symint(ShapeEnv(), POSITIONS_SIZE))
    )
    runnable("b", "a", 4)
    assert received == [(4, "a", "b")]
    with pytest.raises(shape_variants.ShapeSpecializationError, match="inputs differ"):
        _handed_over(
            stored, _sized_trace(order, _token_symint(ShapeEnv(), HIDDEN_SIZE))
        )


def test_a_stored_bucket_does_not_keep_its_graph_alive():
    """put() keeps what a handover compares and a refusal names, not the
    placeholder nodes, which would hold their GraphModule until the warmup
    ends: one compiler deep copy per subgraph and bucket."""
    session = shape_variants.BucketExecutables()
    graph = _stub_graph(STORED_ORDER)
    graph_ref = weakref.ref(graph)
    compiled = lambda *args: args  # noqa: E731
    session.put("dir", "key", graph, compiled)
    del graph
    gc.collect()
    assert graph_ref() is None
    assert session.get("dir", "key", _stub_graph(STORED_ORDER)) is compiled


def test_signature_delta_names_only_the_inputs_that_differ():
    shared = [("torch.bfloat16", (4096,))] * 1245
    stored = tuple(shared + [("torch.int32", ())] * 60 + [("torch.bool", (256,))])
    current = tuple(shared + [("torch.int32", (8,)), ("torch.int32", (1, 1))])

    delta = shape_variants._signature_delta(stored, current)

    assert "1306 inputs vs 1247" in delta
    assert "60x ('torch.int32', ())" in delta
    assert "1x ('torch.bool', (256,))" in delta
    assert "1x ('torch.int32', (8,))" in delta
    assert "torch.bfloat16" not in delta  # the 1245 both traces take


def test_signature_delta_ignores_order():
    a = (("torch.int32", ()), ("torch.bool", (4,)))
    assert shape_variants._signature_delta(a, a[::-1]) == (
        "2 inputs vs 2. Only in the earlier trace: nothing. Only in this one: nothing"
    )


def test_graph_signature_keeps_a_none_placeholder():
    """One entry per placeholder, a None value included, so the signature
    lines up with the arguments and an AOT artifact's stored signature reads
    the same as main's."""
    graph = fx.Graph()
    unused = graph.placeholder("unused")
    unused.meta["example_value"] = None
    x = graph.placeholder("x")
    x.meta["example_value"] = torch.empty(4, 8)
    graph.output(x)
    module = fx.GraphModule(nn.Module(), graph)
    assert shape_variants.graph_signature(module) == (
        "NoneType",
        ("torch.float32", (4, 8)),
    )


def _wider_live_graph(order):
    """Two named weights of one dtype and shape that carry only a GraphArg,
    as when vLLM compiles without AOT compile, plus a third weight Dynamo
    marked ``tensor_dict``, which only the wider live graph lifts."""
    metas = {
        name: torch.empty(HIDDEN, 2, dtype=torch.bfloat16)
        for name in ("l_a_", "l_b_", "l_replica_")
    }
    marks = {name: GRAPHARG for name in order} | {"l_replica_": TENSOR_DICT}
    return _stub_graph(order, metas, marks)


def test_a_wider_live_graph_serves_named_inputs_that_kept_their_order():
    session = shape_variants.BucketExecutables()
    received = []
    session.put(
        "dir", "key", _wider_live_graph(["l_a_", "l_b_"]), lambda *a: received.append(a)
    )
    runnable = session.get(
        "dir", "key", _wider_live_graph(["l_a_", "l_b_", "l_replica_"])
    )
    runnable("a", "b", "replica")
    assert received == [("a", "b")]


def test_a_wider_live_graph_does_not_pick_a_named_input_by_position():
    """Main's pick takes a tensor without ``tensor_dict`` by position, so for
    the swapped weights it would hand each the other's argument; the handover
    refuses instead, as its positional fallback does once a named input moved."""
    session = shape_variants.BucketExecutables()
    session.put("dir", "key", _wider_live_graph(["l_a_", "l_b_"]), lambda *a: a)
    with pytest.raises(shape_variants.ShapeSpecializationError, match="but not fewer"):
        session.get("dir", "key", _wider_live_graph(["l_b_", "l_a_", "l_replica_"]))


def test_a_wider_live_graph_does_not_hand_an_intermediate_a_named_input():
    """Main's pick takes a tensor without ``tensor_dict`` by position, so it
    would give the handed graph's intermediate (no mark) the live graph's
    named input of the same dtype and shape (only a GraphArg); the handover
    refuses that pick, since the inputs are of different kinds."""
    metas = {
        name: torch.empty(HIDDEN, 2, dtype=torch.bfloat16)
        for name in ("getitem_3", "l_n_", "l_replica_")
    }
    marks = {"l_n_": GRAPHARG, "l_replica_": TENSOR_DICT}
    session = shape_variants.BucketExecutables()
    session.put("dir", "key", _stub_graph(["getitem_3"], metas, marks), lambda *a: a)
    with pytest.raises(shape_variants.ShapeSpecializationError, match="but not fewer"):
        session.get("dir", "key", _stub_graph(["l_n_", "l_replica_"], metas, marks))


def _token_symint(shape_env, source, hint=4):
    symbol = shape_env.create_symbol(hint, source, dynamic_dim=DimDynamic.DYNAMIC)
    return shape_env.create_symintnode(symbol, hint=hint, source=source)


POSITIONS_SIZE = TensorPropertySource(LocalSource("positions"), TensorProperty.SIZE, 0)
HIDDEN_SIZE = TensorPropertySource(LocalSource("hidden"), TensorProperty.SIZE, 0)


def _trace_int_metas(specialize_hidden):
    """One trace's inputs, with a ShapeEnv of its own as each Dynamo trace
    has; with ``specialize_hidden`` the trace pinned the hidden size to 4,
    so its graph does not take it."""
    env = ShapeEnv()
    metas = {
        "s_pos": _token_symint(env, POSITIONS_SIZE),
        "s_hid": _token_symint(env, HIDDEN_SIZE),
        "hidden": torch.empty(4, HIDDEN, dtype=torch.bfloat16),
        "weight": torch.empty(HIDDEN, 2, dtype=torch.bfloat16),
    }
    if specialize_hidden:
        assert metas["s_hid"] == 4  # a guard that replaces the symbol by 4
    return metas


def test_input_delta_reads_an_int_inputs_sources_off_its_symbol():
    """The graphs vLLM compiles carry no GraphArg, so the refusal finds an int
    input's sources on its symbol, in its own trace's ShapeEnv, and names
    what the other trace's ShapeEnv concluded about the same source."""
    stored_metas, current_metas = _trace_int_metas(False), _trace_int_metas(True)
    stored = _stub_graph(["s_pos", "s_hid", "hidden", "weight"], stored_metas, {})
    current = _stub_graph(["s_pos", "hidden", "weight"], current_metas, {})
    session = shape_variants.BucketExecutables()
    session.put("dir", "key", stored, lambda *a: a)

    with pytest.raises(shape_variants.ShapeSpecializationError) as info:
        session.get("dir", "key", current)

    named = str(info.value).split("Named, earlier trace: ")[1]
    assert named.startswith("s_hid SymInt")
    assert "from L['hidden'].size()[0]" in named
    # The current trace's ShapeEnv pinned the symbol that reads that source.
    assert "= 4 in this trace" in named


OTHER_SIZE = TensorPropertySource(LocalSource("other"), TensorProperty.SIZE, 0)


@pytest.mark.parametrize("read_by_the_other_trace", [HIDDEN_SIZE, OTHER_SIZE])
def test_input_delta_matches_each_source_of_an_int_inputs_symbol(
    read_by_the_other_trace,
):
    """Duck sizing gives the earlier trace's hidden size one symbol with two
    sources; the current trace pinned whichever one it reads. The refusal
    finds the pinned symbol through either source on its own, not through the
    joined source text or the first source only."""
    env = ShapeEnv()
    symbol = env.create_symbol(4, HIDDEN_SIZE, dynamic_dim=DimDynamic.DUCK)
    assert env.create_symbol(4, OTHER_SIZE, dynamic_dim=DimDynamic.DUCK) == symbol
    assert [s.name for s in env.var_to_sources[symbol]] == [
        HIDDEN_SIZE.name,
        OTHER_SIZE.name,
    ]
    stored_metas = {
        "s_pos": _token_symint(env, POSITIONS_SIZE, hint=8),
        "s_hid": env.create_symintnode(symbol, hint=4, source=HIDDEN_SIZE),
        "hidden": torch.empty(4, HIDDEN, dtype=torch.bfloat16),
        "weight": torch.empty(HIDDEN, 2, dtype=torch.bfloat16),
    }
    current_env = ShapeEnv()
    current_metas = {
        "s_pos": _token_symint(current_env, POSITIONS_SIZE, hint=8),
        "hidden": torch.empty(4, HIDDEN, dtype=torch.bfloat16),
        "weight": torch.empty(HIDDEN, 2, dtype=torch.bfloat16),
    }
    assert _token_symint(current_env, read_by_the_other_trace) == 4  # pinned
    stored = _stub_graph(["s_pos", "s_hid", "hidden", "weight"], stored_metas, {})
    current = _stub_graph(["s_pos", "hidden", "weight"], current_metas, {})
    session = shape_variants.BucketExecutables()
    session.put("dir", "key", stored, lambda *a: a)

    with pytest.raises(shape_variants.ShapeSpecializationError) as info:
        session.get("dir", "key", current)

    named = str(info.value).split("Named, earlier trace: ")[1]
    assert named.startswith("s_hid SymInt")
    assert f"from {HIDDEN_SIZE.name}, {OTHER_SIZE.name}" in named
    assert "= 4 in this trace" in named


def test_input_delta_names_the_earlier_trace_for_an_input_only_this_one_takes():
    metas = _trace_int_metas(False)
    sources = {"s_pos": POSITIONS_SIZE, "s_hid": HIDDEN_SIZE}
    stored = _stub_graph(["s_pos", "hidden", "weight"], metas, sources)
    # Without the weight: a trace that only adds an input is served (see
    # test_a_live_trace_with_one_more_size_is_served_the_handed_inputs).
    current = _stub_graph(["s_pos", "s_hid", "hidden"], metas, sources)
    session = shape_variants.BucketExecutables()
    session.put("dir", "key", stored, lambda *a: a)

    with pytest.raises(shape_variants.ShapeSpecializationError) as info:
        session.get("dir", "key", current)

    named = str(info.value).split("Named, this trace: ")[1]
    assert named.startswith("s_hid SymInt")
    # What the earlier trace's ShapeEnv knows of the symbol s_hid reads.
    assert "in the earlier trace" in named
    assert "in this trace" not in named


def test_a_live_trace_with_one_more_size_is_served_the_handed_inputs():
    """Main's pick (#3677) serves a live trace that takes a size the handed
    graph does not: the handed graph gets its own inputs, in its order."""
    metas = _trace_int_metas(False)
    sources = {"s_pos": POSITIONS_SIZE, "s_hid": HIDDEN_SIZE}
    stored = _stub_graph(["s_pos", "hidden", "weight"], metas, sources)
    current = _stub_graph(["s_pos", "s_hid", "hidden", "weight"], metas, sources)
    session = shape_variants.BucketExecutables()
    received = []
    session.put("dir", "key", stored, lambda *a: received.append(a))

    session.get("dir", "key", current)(4, 8, "hidden", "weight")

    assert received == [(4, "hidden", "weight")]


def test_input_delta_names_the_int_input_one_trace_dropped():
    metas = _trace_int_metas(False)
    sources = {"s_pos": POSITIONS_SIZE, "s_hid": HIDDEN_SIZE}
    stored = _stub_graph(["s_pos", "s_hid", "hidden", "weight"], metas, sources)
    current = _stub_graph(["s_pos", "hidden", "weight"], metas, sources)
    session = shape_variants.BucketExecutables()
    session.put("dir", "key", stored, lambda *a: a)

    with pytest.raises(shape_variants.ShapeSpecializationError) as info:
        session.get("dir", "key", current)

    message = str(info.value)
    assert "4 inputs vs 3" in message
    assert "Named, earlier trace: s_hid SymInt" in message
    assert "from L['hidden'].size()[0]" in message
    assert "in this trace" in message  # what the current ShapeEnv knows of it
    assert "s_pos" not in message.split("Named")[1]  # both traces take it


def _arm_small_collectives():
    small_all_reduce_op._AR_OP = torch.ops.tpu_shape_variants_test.small_collective
    small_all_reduce_op._RS_OP = torch.ops.tpu_shape_variants_test.small_collective
    small_all_reduce_op._RANK = torch.tensor([0], dtype=torch.int32)
    small_all_reduce_op._CORES = 1
    small_all_reduce_op._MESH_RANKS = (0,)
    small_all_reduce_op._DP_COMBINE = True


def _small_collective_fork_hands_buckets_over(cache_root, model_name, retain):
    config, backend = prepare(cache_root)
    _arm_small_collectives()
    if not retain:
        small_all_reduce_op.retain = lambda out: out
    model = build(globals()[model_name], config)
    if not retain:
        # Positive control: the fallback trace lifts no rank buffer, so the
        # bucket the kernel trace compiled cannot be handed to it.
        with pytest.raises(
            shape_variants.ShapeSpecializationError, match="token-count branch"
        ):
            warm(model, config)
        return
    assert warm(model, config) == 1
    # 16 rows took the kernel, 2048 and 4096 vLLM's collective (one wave op).
    assert backend.compiled == [(16, 0), (2048, 1), (4096, 1)]
    CALLS.clear()
    for num_tokens in BUCKETS:
        assert run(model, config, num_tokens).shape[0] == num_tokens
    assert CALLS == [(16, 0), (2048, 1), (4096, 1)]


@pytest.mark.parametrize("retain", [True, False], ids=["retain", "no_retain"])
@pytest.mark.parametrize("model_name", ["SmallAllReduceModel", "SmallCombineModel"])
def test_small_collective_row_fork_hands_buckets_over(tmp_path, model_name, retain):
    """With retain, both sides of the small-collective row fork lift the rank
    buffer and the warmup hands the buckets over; without it, the side that
    skips the kernel lifts no rank buffer and the hand-over is refused."""
    in_child(
        partial(
            _small_collective_fork_hands_buckets_over,
            str(tmp_path),
            model_name,
            retain,
        )
    )


@pytest.mark.parametrize(("enabled", "tag"), [(True, "trace0"), (False, None)])
def test_profile_run_is_in_a_warmup_only_for_sequence_parallel_prefill(
    monkeypatch, enabled, tag
):
    """That feature's profile compile takes the token-count branch its bucket
    serves with; without it (the default hooks, as for every other model) the
    compile stays outside a warmup."""
    from vllm.compilation import wrapper

    from vllm_torchtpu import additional_config_flags
    from vllm_torchtpu.layers.adapter import linear_common
    from vllm_torchtpu.models.qwen3_vl import hooks
    from vllm_torchtpu.runner import tpu_runner

    monkeypatch.setattr(wrapper, "reset_compile_wrapper", lambda model: None)
    monkeypatch.setattr(tpu_runner, "synchronize_device", lambda: None)
    monkeypatch.setattr(linear_common, "_get_quantized_matmul_op", lambda: None)
    monkeypatch.setattr(linear_common, "_get_quantized_matmul_fp4_op", lambda: None)
    runner = tpu_runner.TPUModelRunner.__new__(tpu_runner.TPUModelRunner)
    runner.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cache_dir="", local_cache_dir="", compile_sizes=[16, 32]
        ),
        additional_config={
            additional_config_flags.SEQUENCE_PARALLEL_PREFILL_KEY: enabled
        },
    )
    runner.model_hooks = hooks.make(runner)
    runner.model = None
    runner.enforce_eager = True  # No sampling or pooler precompile after it.
    runner.num_reqs_max_model_len = runner.max_num_blocks_per_req = 1
    runner._initialize_attention_kernels = lambda: None
    runner._backbone_token_paddings = lambda: [16, 32]
    runner._profile_isolated_cache = contextlib.nullcontext
    seen = []
    runner._dummy_run = lambda num_tokens, *_: seen.append(
        (num_tokens, shape_variants.aot_cache_tag())
    )

    runner.profile_run(64)

    assert seen == [(32, tag)]
    assert not shape_variants.in_warmup()


def _run_step_form(model, config, num_tokens):
    """``run``, after recording the step's form as the runner does before each
    step (``sequence_parallel.set_active``)."""
    sequence_parallel.set_active(num_tokens >= SP_ROWS)
    return run(model, config, num_tokens)


class _BucketRowsBackend(FakeTpuBackend):
    """FakeTpuBackend, with the rows taken from the inputs no longer than the
    largest bucket: the padding mask buffer is longer than every bucket."""

    def __call__(self, graph: fx.GraphModule, example_inputs):
        rows = max(
            t.shape[0]
            for t in example_inputs
            if isinstance(t, torch.Tensor) and t.dim() and t.shape[0] <= BUCKETS[-1]
        )
        waves = sum(1 for node in graph.graph.nodes if "wave" in str(node.target))
        self.compiled.append((rows, waves))
        return FakeExecutable(rows, waves, _tensor_shapes(example_inputs))


def _row_gated_padding_hands_buckets_over(cache_root, retain):
    config, _ = prepare(cache_root)
    backend = _BucketRowsBackend()
    tpu_compiler._tpu_backend = backend
    if not retain:
        token_padding._retain_rank = lambda state, mask: mask
    # TP rank 1 of 2; the mask covers a sliced step of the largest bucket.
    token_padding.set_padding_state(
        token_padding.TokenPaddingState.create(
            MAX_TOKENS, "cpu", sequence_parallel_rank=1, sequence_parallel_size=2
        )
    )
    remembered = []
    remember = shape_variants.remember

    def recording(cache_dir, key, graph, runnable):
        remembered.append(shape_variants._input_records(graph))
        remember(cache_dir, key, graph, runnable)

    shape_variants.remember = recording
    model = build(RowGatedPaddingModel, config)
    step = partial(_run_step_form, model, config)
    with set_current_vllm_config(config):
        session = shape_variants.warmup_pass(model, config, BUCKETS, step)
    assert session.traces == 1
    # 16 and 2048 rows ran replicated (one wave op), 4096 sliced (two).
    assert backend.compiled == [(16, 1), (2048, 1), (4096, 2)]
    assert remembered
    takes_rank = [
        any(i.graph_input and "sequence_parallel_rank" in i.name for i in inputs)
        for inputs in remembered
    ]
    if retain:
        # Every compiled graph takes the rank as a named graph input.
        assert all(takes_rank), [[i.name for i in inputs] for inputs in remembered]
    else:
        # Control: without the read the replicated graphs lift no rank.
        assert not all(takes_rank), takes_rank
    CALLS.clear()
    ARG_ORDER.clear()
    for num_tokens in BUCKETS:
        assert step(num_tokens).shape[0] == num_tokens
    assert CALLS == [(16, 1), (2048, 1), (4096, 2)]
    assert all(in_order for _, _, in_order in ARG_ORDER), ARG_ORDER


@pytest.mark.parametrize("retain", [True, False], ids=["retain", "no_retain"])
def test_row_gated_padding_mask_hands_buckets_over(tmp_path, retain):
    """Sequence-parallel MoE with a row threshold: the replicated and sliced
    step forms are two traces. With retain, the replicated side reads the TP
    rank too, both lift the same buffers, and the warmup hands the replicated
    buckets to the sliced trace. Without it the replicated graphs lift no
    rank, and the hand-over still succeeds: the sliced trace's live graph
    takes more inputs and is picked from by name."""
    in_child(partial(_row_gated_padding_hands_buckets_over, str(tmp_path), retain))
