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
import importlib
import multiprocessing
import os
import traceback
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import sympy
import torch
import vllm
from torch import fx, nn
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


@support_torch_compile(dynamic_arg_dims={"x": 0})
class DecodeOnlyModel(nn.Module):
    """Emits 1 WAVE when rpa_decode_only is active, 2 WAVEs otherwise."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
            is_rpa_decode_only_active,
        )

        out = WAVE(x)
        if not is_rpa_decode_only_active():
            out = WAVE(out)
        return out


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


@support_torch_compile(dynamic_arg_dims={"x": 0, "y": 0})
class DecodeOnlyReplicaModel(nn.Module):
    """Two-trace variant whose large trace lifts a replica and splits ``y``."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(HIDDEN), requires_grad=False)
        self.replica = nn.Parameter(torch.ones(3, HIDDEN), requires_grad=False)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
            is_rpa_decode_only_active,
        )

        if x.shape[0] >= 2048:
            y_half = y.unflatten(0, (2, -1))[0].sum()
            return WAVE(WAVE(x * self.replica.sum(0) * self.weight + y_half))
        out = WAVE(x * self.weight + y)
        if not is_rpa_decode_only_active():
            out = WAVE(out)
        return out


@dataclasses.dataclass
class FakeExecutable:
    """Picklable stand-in for torch_tpu's compiled executable.

    A real one has its bucket's shapes baked in, so it is the giveaway when the
    wrong graph serves a bucket: it returns the rows it was compiled for.
    """

    rows: int
    waves: int

    def __call__(self, *args):
        CALLS.append((self.rows, self.waves))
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
        return FakeExecutable(rows, waves)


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


def prepare(cache_root: str, splitting_ops=None):
    """What the pipeline needs, set up inside the child process."""
    os.environ.update(
        VLLM_CACHE_ROOT=cache_root,
        VLLM_DISABLE_COMPILE_CACHE="0",
        VLLM_USE_AOT_COMPILE="1",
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


def _trace_first_compiles_after_every_trace(cache_root, expect_warm=False):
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
                    shape_variants.retrace(model, config, num_tokens)
                    retraces += 1
                # The warmup forward runs the placeholder: right shape, zeros.
                out = run(model, config, num_tokens)
                assert out.shape == (num_tokens, HIDDEN)
            assert not tracked.refused
        # Every trace exists before anything compiles.
        assert retraces == 2
        assert backend.compiled == []
        deferred.compile()

    if expect_warm:
        # Cross-trace cache merge persisted every trace's compiled buckets.
        assert backend.compiled == []
    else:
        # One compile per bucket, biggest first, each with its own trace's structure.
        assert backend.compiled == [(8192, 4), (4096, 2), (2048, 1), (16, 1)]
    CALLS.clear()
    for num_tokens in buckets:
        assert run(model, config, num_tokens).shape[0] == num_tokens
    assert CALLS == [(16, 1), (2048, 1), (4096, 2), (8192, 4)]


def test_trace_first_compiles_every_bucket_once_after_all_traces(tmp_path):
    """TPU_PRECOMPILE_TRACE_FIRST: the same executables as the serial ladder,
    built in one pass once every bucket group has been traced, and reloaded on
    a warm start without recompiling."""
    in_child(partial(_trace_first_compiles_after_every_trace, str(tmp_path), False))
    in_child(partial(_trace_first_compiles_after_every_trace, str(tmp_path), True))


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
    # Use a fresh cache root and config so SplitWaveModel's persisted subgraph_0
    # cache (same input signature as FlatModel) is not replayed.
    backend.compiled.clear()
    os.environ["VLLM_CACHE_ROOT"] = os.path.join(cache_root, "flat")
    flat_config = make_config(splitting_ops=["tpu_shape_variants_test::split"])
    flat = build(FlatModel, flat_config)
    with set_current_vllm_config(flat_config), shape_variants.warmup() as tracked:
        with shape_variants.trace_only() as deferred:
            for num_tokens in BUCKETS[:2]:
                run(flat, flat_config, num_tokens)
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
        _backbone_dummy_runs=lambda n, **_kw: dummy_runs.append(n),
        _rpa_decode_only_buckets=lambda: [],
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


def _decode_only_two_pass(cache_root, expect_warm: bool, trace_first: bool):
    from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
        set_vllm_model_wrapper_context,
    )
    from vllm_torchtpu.runner import rpa_decode_only_graph

    if trace_first:
        os.environ.update(
            TPU_PARALLEL_PRECOMPILE="1",
            TPU_PRECOMPILE_BIGGEST_FIRST="0",
            TPU_PRECOMPILE_PEER_REPLAY="0",
            LOCAL_RANK="0",
        )
    config, backend = prepare(cache_root)
    vllm_torchtpu._patch_vllm_piecewise_backend()
    if trace_first:
        vllm_torchtpu._patch_vllm_compile_all_ranges()
    model = build(DecodeOnlyModel, config)
    decode_buckets = [BUCKETS[0]]

    def run_variant(num_tokens: int, *, rpa_decode_only: bool) -> None:
        with set_vllm_model_wrapper_context(
            mesh=None,  # type: ignore[arg-type]
            vllm_config=config,
            rpa_decode_only=rpa_decode_only,
        ):
            run(model, config, num_tokens)

    with set_current_vllm_config(config):
        decode_runnables = rpa_decode_only_graph.precompile_decode_only_overlay(
            model=model,
            vllm_config=config,
            decode_buckets=decode_buckets,
            trace_first=trace_first,
            run_bucket=partial(run_variant, rpa_decode_only=True),
        )
        mixed_session = shape_variants.warmup_pass(
            model,
            config,
            BUCKETS,
            partial(run_variant, rpa_decode_only=False),
            trace_first=trace_first,
        )

    attached = shape_variants.attach_decode_only_runnables(
        mixed_session, decode_runnables
    )
    assert attached == len(decode_buckets)

    if expect_warm:
        assert backend.compiled == []
    else:
        assert backend.compiled == [
            (BUCKETS[0], 1),
            *((bucket, 2) for bucket in BUCKETS),
        ]

    CALLS.clear()
    run_variant(BUCKETS[0], rpa_decode_only=True)
    run_variant(BUCKETS[0], rpa_decode_only=False)
    run_variant(BUCKETS[1], rpa_decode_only=True)
    run_variant(BUCKETS[2], rpa_decode_only=False)
    assert [
        (BUCKETS[0], 1),
        (BUCKETS[0], 2),
        (BUCKETS[1], 2),
        (BUCKETS[2], 2),
    ] == CALLS


@pytest.mark.parametrize("trace_first", [False, True])
def test_decode_only_graph_two_pass_cold_and_warm(tmp_path, trace_first):
    """Real vLLM pipeline compiles, caches, reloads, and dispatches decode-only."""
    in_child(partial(_decode_only_two_pass, str(tmp_path), False, trace_first))
    in_child(partial(_decode_only_two_pass, str(tmp_path), True, trace_first))


def _decode_only_two_trace_wider_live_graph(cache_root):
    from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
        set_vllm_model_wrapper_context,
    )
    from vllm_torchtpu.runner import rpa_decode_only_graph

    config, backend = prepare(cache_root)
    vllm_torchtpu._patch_vllm_piecewise_backend()
    model = build(DecodeOnlyReplicaModel, config)
    decode_buckets = [BUCKETS[0]]

    def run_variant(num_tokens: int, *, rpa_decode_only: bool):
        with set_vllm_model_wrapper_context(
            mesh=None,  # type: ignore[arg-type]
            vllm_config=config,
            rpa_decode_only=rpa_decode_only,
        ):
            return run_xy(model, config, num_tokens)

    with set_current_vllm_config(config):
        decode_runnables = rpa_decode_only_graph.precompile_decode_only_overlay(
            model=model,
            vllm_config=config,
            decode_buckets=decode_buckets,
            trace_first=False,
            run_bucket=partial(run_variant, rpa_decode_only=True),
        )
        mixed_session = shape_variants.warmup_pass(
            model,
            config,
            BUCKETS,
            partial(run_variant, rpa_decode_only=False),
            trace_first=False,
        )

    assert mixed_session.traces == 1
    attached = shape_variants.attach_decode_only_runnables(
        mixed_session, decode_runnables
    )
    assert attached == len(decode_buckets)
    assert backend.compiled == [
        (BUCKETS[0], 1),
        *((bucket, 2) for bucket in BUCKETS),
    ]

    CALLS.clear()
    ARGS.clear()
    assert run_variant(BUCKETS[0], rpa_decode_only=True).shape[0] == BUCKETS[0]
    assert run_variant(BUCKETS[0], rpa_decode_only=False).shape[0] == BUCKETS[0]
    assert run_variant(BUCKETS[1], rpa_decode_only=True).shape[0] == BUCKETS[1]
    assert [(BUCKETS[0], 1), (BUCKETS[0], 2), (BUCKETS[1], 2)] == CALLS
    weight, replica = ((HIDDEN,), 1.0), ((3, HIDDEN), 1.0)
    x, y = [[((n, HIDDEN), value) for n in BUCKETS] for value in (1.0, 2.0)]
    assert [
        [x[0], 16, weight, y[0]],
        [x[0], 16, weight, y[0]],
        [y[1], 2048, replica, x[1], 2048, weight],
    ] == ARGS, ARGS


def test_decode_only_graph_attaches_to_wider_live_trace(tmp_path):
    """Decode-only bucket attaches to a wider large-bucket live trace."""
    in_child(partial(_decode_only_two_trace_wider_live_graph, str(tmp_path)))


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
