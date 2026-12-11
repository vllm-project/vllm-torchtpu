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
"""Whole-step decode program (WS9 W1): which compile region can hold it.

A tiny backbone decorated like MiniMaxM3Model (``@support_torch_compile`` with
``input_ids``/``positions`` dim 0 dynamic, a weight, attention metadata read
from the forward context) is followed by a step tail shaped like the S6a
region: a head + argmax on ``logits_indices`` rows (a per-request dim, not
the token dim), a cache write through a mutating custom op (stand-in for the
donated ``write_layers_op``), ``seq_lens_buffer.copy_`` and the RNG counter
returned advanced. Python ints (``rows``) are static per bucket.

(a) A runner ``torch.compile(fullgraph=True, dynamic=False)`` over
``model(...)`` + tail: vLLM's wrapper returns ``self.forward`` while Dynamo is
compiling (decorators.py ``__call__``), so the backbone traces inline. One
graph, VllmBackend never runs, the side effects are in the graph and survive
aot_autograd as mutated-input outputs, and a new ``rows`` recompiles.

(b) The tail inside a ``@support_torch_compile`` module: vLLM traces once with
the token dim symbolic, drops every guard and compiles each compile size from
that one graph (``create_concrete_args`` sets every symbol to the bucket). A
per-request dim keeps the traced bucket's size in every other bucket (or
becomes the token count if marked dynamic), and a Python int is frozen at the
first trace. Both are asserted here as the hazards of option (b).

The vLLM pipeline is real (decorator -> VllmBackend -> PiecewiseBackend ->
TpuCompilerAdaptor); only torch_tpu's TpuBackend is a recorder, as in
tests/compilation/test_shape_variants.py.
"""

import dataclasses
import os
from functools import partial

import torch
from torch import fx, nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import (
    CompilationConfig,
    CompilationMode,
    DeviceConfig,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.forward_context import get_forward_context, set_forward_context

import vllm_torchtpu
from tests.compilation.test_shape_variants import in_child
from vllm_torchtpu.compilation import tpu_compiler

H, V, K = 8, 32, 7
BLOCK = 1 + K
MAX_REQS = 8
BUCKETS = [8, 16, 32]  # pure-decode token buckets: rows * (1 + K)

_lib = torch.library.Library("ws9_whole_step_test", "FRAGMENT")
_lib.define("write_cache(Tensor(a!) cache, Tensor rows, Tensor idx) -> ()")


def _write_cache(cache, rows, idx):
    cache.index_copy_(0, idx, rows)


_lib.impl("write_cache", _write_cache, "CPU")
_lib.impl("write_cache", _write_cache, "Meta")
WRITE_CACHE = torch.ops.ws9_whole_step_test.write_cache


class Backbone(nn.Module):
    """MiniMaxM3Model's compile surface: a weight, dynamic token inputs and
    attention metadata read from the forward context."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.prefix = prefix
        self.embed = nn.Parameter(torch.randn(V, H), requires_grad=False)
        self.w = nn.Parameter(torch.randn(H, H), requires_grad=False)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor):
        seq_lens = get_forward_context().attn_metadata["seq_lens"]
        h = self.embed[input_ids] + positions.to(torch.float32)[:, None]
        return (h @ self.w) + seq_lens.to(torch.float32).sum()


DecoratedBackbone = support_torch_compile(
    dynamic_arg_dims={"input_ids": 0, "positions": 0}
)(type("DecoratedBackbone", (Backbone,), {}))


def tail(h, head, logits_indices, counter, seq_lens_buffer, cache, rows: int):
    """S6a-shaped tail: head on per-request rows, cache write, buffer copy_."""
    tokens = (h[logits_indices] @ head).argmax(-1).to(torch.int32)
    idx = torch.arange(logits_indices.shape[0])
    WRITE_CACHE(cache, h[logits_indices], idx)
    seq_lens_buffer.copy_(seq_lens_buffer + tokens)
    # A static per-bucket Python int (S6a's rows / src_len / rejected_len).
    return tokens, counter + rows


def step_inputs(rows: int):
    torch.manual_seed(rows)
    t = rows * BLOCK
    return dict(
        input_ids=torch.randint(0, V, (t,)),
        positions=torch.arange(t),
        logits_indices=torch.arange(rows) * BLOCK + K,
        counter=torch.zeros((), dtype=torch.int64),
        seq_lens_buffer=torch.zeros(rows, dtype=torch.int32),
        cache=torch.zeros(64, H),
        # Attention md is padded to a fixed request count, as served.
        md={"seq_lens": torch.full((MAX_REQS,), 5, dtype=torch.int32)},
    )


@dataclasses.dataclass
class Recorder:
    """TpuBackend stand-in: records each compiled graph's input shapes."""

    compiled: list = dataclasses.field(default_factory=list)

    def __call__(self, graph: fx.GraphModule, example_inputs):
        shapes = [
            tuple(t.shape) for t in example_inputs if isinstance(t, torch.Tensor)
        ]
        self.compiled.append(shapes)

        def run(*args):
            return graph(*args)

        return run


def make_config() -> VllmConfig:
    from vllm.platforms import current_platform

    original = type(current_platform).check_and_update_config
    type(current_platform).check_and_update_config = classmethod(
        lambda cls, config: None
    )
    try:
        config = VllmConfig(
            device_config=DeviceConfig(device="cpu"),
            scheduler_config=SchedulerConfig(
                max_num_batched_tokens=BUCKETS[-1],
                max_num_seqs=BUCKETS[-1],
                max_model_len=1024,
                is_encoder_decoder=False,
            ),
            compilation_config=CompilationConfig(
                mode=CompilationMode.VLLM_COMPILE,
                backend="",  # TpuPlatform.get_compile_backend()
                compile_sizes=list(BUCKETS),
                splitting_ops=[],  # as TpuPlatform.check_and_update_config
                cudagraph_capture_sizes=[],
            ),
        )
    finally:
        type(current_platform).check_and_update_config = original
    pc = config.compilation_config.pass_config
    for field in dataclasses.fields(pc):
        if isinstance(getattr(pc, field.name), bool):
            setattr(pc, field.name, False)
    type(config.compilation_config).get_compile_ranges = lambda self: []
    return config


def prepare(cache_root: str):
    os.environ.update(
        VLLM_CACHE_ROOT=cache_root,
        VLLM_DISABLE_COMPILE_CACHE="1",
        VLLM_USE_AOT_COMPILE="0",
    )
    tpu_compiler.compute_tpu_compilation_hash = lambda config: "test"
    vllm_torchtpu._patch_vllm_aot_compile_cache_key()
    vllm_torchtpu._patch_vllm_piecewise_backend()
    recorder = Recorder()
    tpu_compiler._tpu_backend = recorder
    return make_config(), recorder


# --- (a) runner-level region over the uncompiled backbone ---------------------


def _option_a(cache_root):
    from torch._dynamo.backends.common import aot_autograd

    config, vllm_backend = prepare(cache_root)
    with set_current_vllm_config(config):
        model = DecoratedBackbone(vllm_config=config, prefix="backbone")
    head = torch.randn(H, V)

    dynamo_graphs, fw_graphs = [], []

    def fw(gm, _):
        fw_graphs.append(gm)
        return gm

    aot = aot_autograd(fw_compiler=fw, keep_inference_input_mutations=False)

    def backend(gm, example_inputs):
        dynamo_graphs.append(gm)
        return aot(gm, example_inputs)

    @torch.compile(backend=backend, fullgraph=True, dynamic=False)
    def whole_step(model, input_ids, positions, logits_indices, counter, slb,
                   cache, rows):
        h = model(input_ids=input_ids, positions=positions)
        return tail(h, head, logits_indices, counter, slb, cache, rows)

    def reference(x, rows):
        with set_forward_context(x["md"], config):
            h = Backbone.forward(model, x["input_ids"], x["positions"])
        return tail(h, head, x["logits_indices"], x["counter"],
                    x["seq_lens_buffer"], x["cache"], rows)

    for i, rows in enumerate((2, 4)):
        x, y = step_inputs(rows), step_inputs(rows)
        want = reference(y, rows)
        with set_forward_context(x["md"], config):
            got = whole_step(model, x["input_ids"], x["positions"],
                             x["logits_indices"], x["counter"],
                             x["seq_lens_buffer"], x["cache"], rows)
        for a, b in zip(got, want):
            torch.testing.assert_close(a, b)
        # The side effects ran: buffer and cache equal the eager tail's.
        torch.testing.assert_close(x["seq_lens_buffer"], y["seq_lens_buffer"])
        torch.testing.assert_close(x["cache"], y["cache"])
        assert x["cache"].abs().sum() > 0
        # One graph per rows value (guards kept, unlike vLLM's wrapper).
        assert len(dynamo_graphs) == i + 1

    # vLLM's backend never ran: the decorated backbone traced inline.
    assert vllm_backend.compiled == []
    gm = dynamo_graphs[0]
    targets = [str(n.target) for n in gm.graph.nodes]
    assert any("write_cache" in t for t in targets)
    assert any("copy_" in t for t in targets)
    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    # The forward-context md tensor and the weights are graph inputs.
    assert any("seq_lens" in n.name for n in placeholders), [
        n.name for n in placeholders
    ]
    assert sum("embed" in n.name or "_w" in n.name for n in placeholders) >= 2
    # aot_autograd (keep_inference_input_mutations=False, as TpuBackend) keeps
    # both mutations as extra outputs: 2 mutated inputs + 2 user outputs.
    out = next(n for n in fw_graphs[0].graph.nodes if n.op == "output")
    assert len(out.args[0]) == 4, out.args[0]


def test_runner_region_traces_backbone_and_tail_as_one_graph(tmp_path):
    in_child(partial(_option_a, str(tmp_path)))


# --- (b) the tail inside vLLM's compiled module ------------------------------


class _WholeStep(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.prefix = prefix
        self.backbone = DecoratedBackbone(vllm_config=vllm_config,
                                          prefix="backbone")
        self.head = nn.Parameter(torch.randn(H, V), requires_grad=False)

    def forward(self, input_ids, positions, logits_indices, counter,
                seq_lens_buffer, cache, rows: int):
        h = self.backbone(input_ids=input_ids, positions=positions)
        return tail(h, self.head, logits_indices, counter, seq_lens_buffer,
                    cache, rows)


def _option_b(cache_root, mark_rows_dynamic):
    config, recorder = prepare(cache_root)
    dims = {"input_ids": 0, "positions": 0}
    if mark_rows_dynamic:
        dims |= {"logits_indices": 0, "seq_lens_buffer": 0}
    cls = support_torch_compile(dynamic_arg_dims=dims)(
        type("WholeStep", (_WholeStep,), {})
    )
    with set_current_vllm_config(config):
        model = cls(vllm_config=config, prefix="whole_step")
        x = step_inputs(2)  # first call: bucket 16, rows 2
        with set_forward_context(x["md"], config):
            model(x["input_ids"], x["positions"], x["logits_indices"],
                  x["counter"], x["seq_lens_buffer"], x["cache"], 2)
        # One trace, compiled for every bucket, with the backbone inlined.
        assert len(recorder.compiled) == len(BUCKETS)
        # Bucket 32 at rows 4 runs the graph traced at rows 2, guards dropped:
        # the static int stays 2 (counter + 2), no retrace.
        # The rows-shaped ops are frozen too: the cache write traced with 2
        # rows meets 4 rows of indices and fails (or, eagerly, would give
        # counter + 2). Either way bucket 32 cannot serve rows 4.
        x = step_inputs(4)
        try:
            with set_forward_context(x["md"], config):
                _, counter = model(x["input_ids"], x["positions"],
                                   x["logits_indices"], x["counter"],
                                   x["seq_lens_buffer"], x["cache"], 4)
        except (IndexError, RuntimeError):
            counter = None
        assert counter is None or int(counter) == 2, counter
        assert len(recorder.compiled) == len(BUCKETS)
    # The per-request inputs of each bucket's executable.
    want = [b // BLOCK for b in BUCKETS]  # rows of each bucket: 1, 2, 4
    got = []
    for shapes in recorder.compiled:
        got.append(sorted({s[0] for s in shapes if len(s) == 1}))
    return got, want


def _option_b_static(cache_root):
    got, want = _option_b(cache_root, mark_rows_dynamic=False)
    # Hazard: every bucket keeps rows=2 (the traced bucket's) instead of 1/2/4.
    for bucket, rows, sizes in zip(BUCKETS, want, got):
        assert 2 in sizes and (rows == 2 or rows not in sizes), (bucket, sizes)


def _option_b_dynamic(cache_root):
    got, want = _option_b(cache_root, mark_rows_dynamic=True)
    # Hazard: concretize() sets every symbol to the token bucket, so the
    # per-request inputs become T long (8/16/32), not rows (1/2/4).
    for bucket, rows, sizes in zip(BUCKETS, want, got):
        assert bucket in sizes and rows not in sizes, (bucket, sizes)


def test_vllm_module_freezes_per_request_dims_at_the_traced_bucket(tmp_path):
    in_child(partial(_option_b_static, str(tmp_path)))


def test_vllm_module_concretizes_per_request_dims_to_the_token_bucket(tmp_path):
    in_child(partial(_option_b_dynamic, str(tmp_path)))
