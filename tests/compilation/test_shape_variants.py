# SPDX-License-Identifier: Apache-2.0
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
from vllm_torchtpu.layers.adapter import small_all_reduce_op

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


@support_torch_compile(dynamic_arg_dims={"x": 0})
class WaveModel(nn.Module):
    """One opaque call per 2048 tokens -- the shape of commit 2e3e9a495."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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


def warm(model, config, buckets=BUCKETS) -> int:
    """What TPUModelRunner._precompile_backbone does, minus the runner.

    Returns the number of extra traces the ladder needed.
    """
    retraces = 0
    with set_current_vllm_config(config), shape_variants.warmup() as tracked:
        for num_tokens in buckets:
            if tracked.needs_retrace(num_tokens):
                shape_variants.retrace(model, config)
                retraces += 1
            run(model, config, num_tokens)
    return retraces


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
    # "Donation requested for invalid buffer", job j-14584b09).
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


def _traced_files_patch_on_real_aot(cache_root):
    """aot_traced_files' patch on vLLM's real AOT save and load.

    The cold warm-up (two traces: the shape-variant retrace adds one) saves a
    traced-file list beside each AOT artifact. The warm start replays each
    list, compiles nothing and stays in the cold start's piecewise dir. This
    small model's two traced sets may agree anyway; what the test pins is that
    the patch's hooks fire on real vLLM: the cache-dir check matches, the list
    is saved for every trace, and the load replays it.
    """
    import glob

    from vllm_torchtpu.compilation import aot_traced_files

    config, backend = prepare(cache_root)
    aot_traced_files.patch_vllm_aot_traced_files()
    starts = count_starts()
    root = os.path.join(cache_root, "torch_compile_cache")

    def piecewise_dirs():
        return sorted(d for d in os.listdir(root) if d != "torch_aot_compile")

    assert warm(build(WaveModel, config), config) == 1
    pattern = os.path.join(root, "torch_aot_compile", "*", "rank_0_0", "model")
    lists = glob.glob(pattern + ".traced_files.json")
    assert starts.traced == 2 and len(lists) == 2, lists
    for path in lists:
        artifact = path.removesuffix(".traced_files.json")
        assert aot_traced_files.read_traced_files(artifact)
    cold_dirs = piecewise_dirs()
    assert len(cold_dirs) == 1, cold_dirs

    logged = []
    info = aot_traced_files.logger.info

    def record(msg, *args):
        logged.append(msg % args)
        info(msg, *args)

    aot_traced_files.logger.info = record
    try:
        torch._dynamo.reset()
        backend.compiled.clear()
        starts.traced = starts.loaded = 0
        assert warm(build(WaveModel, config), config) == 1
    finally:
        aot_traced_files.logger.info = info
    assert (starts.traced, starts.loaded) == (0, 2)
    assert backend.compiled == []
    replay = "Hashing the cold compile's traced files"
    replays = [m for m in logged if m.startswith(replay)]
    assert len(replays) == 2, logged
    assert piecewise_dirs() == cold_dirs


def test_traced_files_patch_saves_and_replays_on_real_aot(tmp_path):
    in_child(partial(_traced_files_patch_on_real_aot, str(tmp_path)))


def _session_does_not_outlive_warmup(cache_root):
    config, _ = prepare(cache_root)
    warm(build(FlatModel, config), config)
    assert shape_variants._session is None


def test_nothing_survives_warmup(tmp_path):
    in_child(partial(_session_does_not_outlive_warmup, str(tmp_path)))


def _refused_bucket_never_retraced_raises(cache_root):
    config, _ = prepare(cache_root)
    model = build(WaveModel, config)
    warm(model, config, buckets=[BUCKETS[0]])  # ladder stops before 4096
    with pytest.raises(shape_variants.ShapeSpecializationError, match="never compiled"):
        run(model, config, BUCKETS[-1])  # the poisoned runnable is invoked


def test_a_refused_bucket_nobody_retraced_raises(tmp_path):
    """The closure left behind has to raise, not return something plausible."""
    in_child(partial(_refused_bucket_never_retraced_raises, str(tmp_path)))


def test_warmup_scope_survives_a_failure():
    """A failed warmup must not leave the session pinned for the next one."""
    with pytest.raises(RuntimeError), shape_variants.warmup():
        raise RuntimeError("boom")
    assert shape_variants._session is None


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


def _stub_graph(order, metas=None):
    """A GraphModule whose placeholders carry the given names and metas."""
    if metas is None:
        metas = {
            "hidden_states": torch.empty(4, HIDDEN, dtype=torch.bfloat16),
            "gate_weight": torch.empty(HIDDEN, 2, dtype=torch.bfloat16),
            "dp_metadata": torch.empty(3, dtype=torch.int32),
        }
    graph = fx.Graph()
    nodes = []
    for name in order:
        node = graph.placeholder(name)
        node.meta["val"] = metas[name]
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
    with pytest.raises(
        shape_variants.ShapeSpecializationError, match="TPU_KERNEL_ITER_MODE"
    ):
        session.get("dir", "key", _stub_graph(list(renamed), renamed))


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
        with pytest.raises(Exception, match="token-count branch"):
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
    """Both sides of the small-collective row fork lift the rank buffer."""
    in_child(
        partial(
            _small_collective_fork_hands_buckets_over,
            str(tmp_path),
            model_name,
            retain,
        )
    )


# --- A token-count branch whose sides lift different SymInts ---------------
#
# Two dynamic inputs get two symbols. A side of the branch that combines them
# elementwise proves them equal and the second symbol disappears from its
# graph's inputs; the other side never relates them and lifts both. The
# tensors are the same on both sides, so the hand-over must not be refused
# (GLM-5.2 trial-4: 2079 inputs vs 2078, "1x SymInt", buckets 4..32 vs 64).

TIE_ROWS = 32


@support_torch_compile(dynamic_arg_dims={"x": 0, "positions": 0})
class TiedSymbolsModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        p = positions.to(x.dtype)
        # x + p ties the positions' length to the rows; x * sum(p) leaves it
        # free: its symbol is an input of its own.
        y = x + p.unsqueeze(-1) if x.shape[0] > TIE_ROWS else x * p.sum()
        return WAVE(y)


def _run_tied(model, config, num_tokens):
    with set_forward_context({}, config):
        return model(
            torch.zeros(num_tokens, HIDDEN), torch.zeros(num_tokens, dtype=torch.long)
        )


def _scalar_only_difference_hands_buckets_over(cache_root):
    buckets = [16, 64]
    config, backend = prepare(cache_root)
    config.compilation_config.compile_sizes = buckets
    model = build(TiedSymbolsModel, config)
    symints = []
    original = tpu_compiler.TpuCompilerAdaptor.compile

    def capture(self, graph, *args, **kwargs):
        symints.append(
            sum(
                isinstance(shape_variants._placeholder_value(n), torch.SymInt)
                for n in shape_variants._placeholder_nodes(graph)
            )
        )
        return original(self, graph, *args, **kwargs)

    tpu_compiler.TpuCompilerAdaptor.compile = capture
    try:
        with set_current_vllm_config(config), shape_variants.warmup() as tracked:
            for num_tokens in buckets:
                if tracked.needs_retrace(num_tokens):
                    shape_variants.retrace(model, config)
                _run_tied(model, config, num_tokens)
    finally:
        tpu_compiler.TpuCompilerAdaptor.compile = original
    # The premise: the two traces really lift a different number of SymInts.
    assert len(set(symints)) == 2, symints
    assert backend.compiled == [(16, 1), (64, 1)]
    CALLS.clear()
    for num_tokens in (16, 64, 16):
        assert _run_tied(model, config, num_tokens).shape[0] == num_tokens
    assert CALLS == [(16, 1), (64, 1), (16, 1)]


def test_branch_lifting_a_different_symint_set_hands_buckets_over(tmp_path):
    in_child(partial(_scalar_only_difference_hands_buckets_over, str(tmp_path)))


def _symint(value: int):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import (
        DimDynamic,
        ShapeEnv,
        StatelessSymbolicContext,
    )

    mode = FakeTensorMode(shape_env=ShapeEnv())
    fake = mode.from_tensor(
        torch.empty(value),
        symbolic_context=StatelessSymbolicContext(dynamic_sizes=[DimDynamic.DYNAMIC]),
    )
    return fake.shape[0]


def test_handover_fills_a_symint_only_the_executable_takes():
    metas = {
        "s72": _symint(8),
        "hidden_states": torch.empty(4, HIDDEN, dtype=torch.bfloat16),
        "s80": _symint(8),
        "gate_weight": torch.empty(HIDDEN, 2, dtype=torch.bfloat16),
    }
    session = shape_variants.BucketExecutables()
    received = []
    session.put(
        "dir", "key", _stub_graph(list(metas), metas), lambda *a: received.append(a)
    )
    current = ["s72", "gate_weight", "hidden_states"]  # no s80, reordered
    runnable = session.get("dir", "key", _stub_graph(current, metas), 32)
    runnable(32, "gate", "hidden")
    # The executable's own s80 is the constant it was compiled with.
    assert received == [(32, "hidden", 32, "gate")]
    # Without the bucket size there is nothing to fill it with.
    with pytest.raises(shape_variants.ShapeSpecializationError, match="s80"):
        session.get("dir", "key", _stub_graph(current, metas))


def test_handover_drops_a_symint_only_this_trace_takes():
    metas = {
        "s72": _symint(8),
        "hidden_states": torch.empty(4, HIDDEN, dtype=torch.bfloat16),
        "s80": _symint(8),
    }
    session = shape_variants.BucketExecutables()
    received = []
    session.put(
        "dir",
        "key",
        _stub_graph(["s72", "hidden_states"], metas),
        lambda *a: received.append(a),
    )
    runnable = session.get(
        "dir", "key", _stub_graph(["s72", "hidden_states", "s80"], metas), 16
    )
    runnable(16, "hidden", 16)
    assert received == [(16, "hidden")]


def test_handover_still_refuses_a_tensor_difference_beside_a_symint_one():
    metas = {
        "s80": _symint(8),
        "hidden_states": torch.empty(4, HIDDEN, dtype=torch.bfloat16),
        "gate_weight": torch.empty(HIDDEN, 2, dtype=torch.bfloat16),
        "router_bias": torch.empty(2, dtype=torch.bfloat16),
    }
    session = shape_variants.BucketExecutables()
    session.put(
        "dir",
        "key",
        _stub_graph(["s80", "hidden_states", "gate_weight"], metas),
        lambda *a: a,
    )
    with pytest.raises(shape_variants.ShapeSpecializationError, match="router_bias"):
        session.get(
            "dir", "key", _stub_graph(["hidden_states", "router_bias"], metas), 16
        )


# --- Peer replay (TPU_PRECOMPILE_PEER_REPLAY) across traces ----------------
#
# With peer replay, compile_all_ranges gives each bucket one owner per host and
# every other rank replays the owner's artifact. A token-count branch splits
# the ladder over several traces, and a bucket a trace refuses is never saved,
# so a rank must not wait for it; a bucket an earlier trace built is handed
# over, so it is not compiled or awaited again; and a replayed runnable has to
# hand over like a compiled one -- including across a SymInt-only difference
# (b4e395d92). Two ranks run concurrently, each in its own process, sharing
# one cache root as the ranks of a host do.


def _peer_rank(cache_root, model_name, buckets, rank, ranks):
    os.environ.update(
        TPU_PARALLEL_PRECOMPILE="1",
        TPU_PRECOMPILE_BIGGEST_FIRST="1",
        TPU_PRECOMPILE_PEER_REPLAY="1",
        LOCAL_RANK=str(rank),
    )
    from vllm.distributed import parallel_state

    # One host of `ranks` ranks: ranks_per_host() reads these two.
    parallel_state.get_world_group = lambda: SimpleNamespace(world_size=ranks)
    parallel_state.get_node_count = lambda: 1
    vllm_torchtpu._patch_vllm_compile_all_ranges()
    tpu_compiler._PEER_POLL_S = 0.05
    config, backend = prepare(cache_root)
    config.compilation_config.compile_sizes = list(buckets)
    config.parallel_config.rank = rank

    replays = []
    original = tpu_compiler.TpuCompilerAdaptor._replay_from_peer

    def counted(self, key, *args, **kwargs):
        found = original(self, key, *args, **kwargs)
        if found is not None:
            replays.append(key)
        return found

    tpu_compiler.TpuCompilerAdaptor._replay_from_peer = counted
    runner = _run_tied if model_name == "TiedSymbolsModel" else run
    model = build(globals()[model_name], config)
    with set_current_vllm_config(config), shape_variants.warmup() as tracked:
        for num_tokens in buckets:
            if tracked.needs_retrace(num_tokens):
                shape_variants.retrace(model, config)
            runner(model, config, num_tokens)
    CALLS.clear()
    for num_tokens in buckets:
        assert runner(model, config, num_tokens).shape[0] == num_tokens
    return {
        "rank": rank,
        "compiled": list(backend.compiled),
        "calls": list(CALLS),
        "replays": sorted(replays),
    }


def _rank_child(target, result):
    try:
        out = target()
    except BaseException:
        result.put((None, traceback.format_exc()[-MAX_REPORT:]))
    else:
        result.put((out, None))


def in_ranks(targets) -> list[dict]:
    """Run one compiling body per rank, concurrently, each in its own spawned
    process (see in_child); returns their results in rank order."""
    ctx = multiprocessing.get_context("spawn")
    result = ctx.Queue()
    processes = [
        ctx.Process(target=_rank_child, args=(target, result)) for target in targets
    ]
    for process in processes:
        process.start()
    outs, failures = [], []
    try:
        for _ in processes:
            out, failure = result.get(timeout=300)
            (failures if failure else outs).append(failure or out)
    finally:
        for process in processes:
            process.join(10)
            if process.is_alive():
                process.terminate()
                process.join()
    if failures:
        raise AssertionError("rank failed:\n" + "\n".join(failures))
    return sorted(outs, key=lambda out: out["rank"])


def _artifacts(cache_root, rank):
    found = {}
    pattern = os.path.join(cache_root, "torch_compile_cache", "*", f"rank_{rank}_0")
    for rank_dir in __import__("glob").glob(pattern):
        for dirpath, _, files in os.walk(rank_dir):
            for name in files:
                if name.startswith("artifact_"):
                    path = os.path.join(dirpath, name)
                    found[os.path.relpath(path, rank_dir)] = path
    return found


@pytest.mark.parametrize(
    "model_name, buckets, owned, structure",
    [
        # Biggest first in a snake over 2 ranks: 4096 -> rank 0; 2048, 16 ->
        # rank 1. The first trace refuses 4096 and the second hands 16 and
        # 2048 over, so each rank compiles exactly the buckets it owns.
        (
            "WaveModel",
            [16, 2048, 4096],
            [[(4096, 2)], [(2048, 1), (16, 1)]],
            [(16, 1), (2048, 1), (4096, 2)],
        ),
        # The trial-4 shape: the 64 trace lifts one SymInt fewer than the 16
        # trace, so rank 0 hands its *replayed* 16 over a scalar difference.
        (
            "TiedSymbolsModel",
            [16, 64],
            [[(64, 1)], [(16, 1)]],
            [(16, 1), (64, 1)],
        ),
    ],
    ids=["two_traces", "symint_handover"],
)
def test_peer_replay_hands_buckets_across_traces(
    tmp_path, model_name, buckets, owned, structure
):
    cache_root = str(tmp_path)
    outs = in_ranks(
        [partial(_peer_rank, cache_root, model_name, buckets, r, 2) for r in (0, 1)]
    )
    # Each bucket compiled once on the host, by its owner ...
    assert [out["compiled"] for out in outs] == owned
    # ... replayed by the other rank, never awaited when refused ...
    assert sum(len(out["replays"]) for out in outs) == len(buckets)
    # ... and every bucket still runs the executable of its own structure.
    assert [out["calls"] for out in outs] == [structure, structure]
    # One file per bucket on the host: each rank's entry is a hard link.
    mine, theirs = _artifacts(cache_root, 0), _artifacts(cache_root, 1)
    assert sorted(mine) == sorted(theirs) and len(mine) == len(buckets)
    for rel, path in mine.items():
        assert os.path.samefile(path, theirs[rel]), rel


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
