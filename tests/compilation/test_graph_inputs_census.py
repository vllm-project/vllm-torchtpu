# SPDX-License-Identifier: Apache-2.0
"""TPU_HOST_LOG_GRAPH_INPUTS (compilation/graph_inputs_census.py): the census of
a Dynamo graph counts its placeholders by source kind and layer-agnostic group."""

import logging

import torch

from vllm_torchtpu.compilation import graph_inputs_census as C


class _Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.randn(8, 8), requires_grad=False)
        self.s = torch.nn.Parameter(torch.randn(8), requires_grad=False)
        self.register_buffer("b", torch.randn(8))
        self.kv_cache = torch.zeros(4, 8)  # plain attribute, like a KV cache

    def forward(self, x):
        y = (x @ self.w) * self.s + self.b
        self.kv_cache[:1].copy_(y[:1])
        return y


class _Model(torch.nn.Module):
    def __init__(self, n=5):
        super().__init__()
        self.layers = torch.nn.ModuleList(_Layer() for _ in range(n))
        self.head = torch.nn.Parameter(torch.randn(8, 3), requires_grad=False)

    def forward(self, x, positions):
        for layer in self.layers:
            x = layer(x) + positions.unsqueeze(-1)
        return x @ self.head


def _graph():
    seen = []

    def backend(gm, example_inputs):
        seen.append((gm, example_inputs))
        return gm.forward

    torch._dynamo.reset()
    m = _Model()
    f = torch.compile(m, backend=backend, fullgraph=True, dynamic=False)
    with torch.no_grad():
        f(torch.randn(2, 8), torch.arange(2.0))
    return seen[0]


def test_census_counts_kinds_and_groups():
    gm, ex = _graph()
    c = C.census(gm, ex)
    # 2 args + 5 x (w, s) params + head + 5 buffers + 5 kv caches.
    assert c["total"] == 2 + 10 + 1 + 5 + 5
    assert c["kinds"]["parameter"] == 11
    assert c["kinds"]["buffer"] == 5
    assert c["kinds"]["module_attr"] == 5
    assert c["kinds"]["argument"] == 2
    groups = {g[0]: g for g in c["groups"]}
    per_layer = [g for g in c["groups"] if g[2] == 5]
    assert len(per_layer) == 4  # w, s, b, kv_cache, each once per layer
    assert all("_N_" in g[0] for g in per_layer)
    kv = [g for g in per_layer if "kv_cache" in g[0]]
    assert kv and kv[0][1] == "module_attr" and kv[0][3] == "float32[4, 8]"
    assert sum(g[2] for g in groups.values()) == c["total"]
    assert c["kinds"]["anchor_only"] == 0 and all(g[4] == 0 for g in c["groups"])


def test_anchor_only_inputs_are_counted():
    gm, ex = _graph()
    # Rewire one layer's scale `s` so its only user is an op named like the MKB anchor.
    node = next(n for n in gm.graph.nodes if n.op == "placeholder" and "modules_2_" in n.name
                and n.name.endswith("parameters_s_"))

    def minimax_m3_mkb_anchor_0(t):
        return t

    with gm.graph.inserting_after(node):
        fake = gm.graph.call_function(minimax_m3_mkb_anchor_0, (node,))
    for u in list(node.users):
        if u is not fake:
            u.replace_input_with(node, fake)
    c = C.census(gm, ex)
    # The anchor's output is used (positions + 0 * z in the model), but the
    # input itself feeds nothing else: anchor-only.
    assert c["kinds"]["anchor_only"] == 1
    g = [g for g in c["groups"] if g[0].endswith("parameters_s_")][0]
    assert g[2] == 5 and g[4] == 1


def test_log_census_threshold_and_once(caplog):
    gm, ex = _graph()
    C._SEEN.clear()
    assert C.log_census(gm, ex, 0, "t") is None
    assert C.log_census(gm, ex, 10_000, "t") is None
    with caplog.at_level(logging.INFO):
        assert C.log_census(gm, ex, 5, "t") is not None
        assert C.log_census(gm, ex, 5, "t") is None  # once per graph signature
    lines = [r.getMessage() for r in caplog.records if "TPU_HOST_LOG_GRAPH_INPUTS" in r.getMessage()]
    assert lines and "23 inputs" in lines[0]


def test_env_off_by_default_and_out_of_cache_key(monkeypatch):
    from vllm_torchtpu import envs
    from vllm_torchtpu.compilation import tpu_compiler

    monkeypatch.delenv("TPU_HOST_LOG_GRAPH_INPUTS", raising=False)
    assert envs.TPU_HOST_LOG_GRAPH_INPUTS == 0
    src = open(tpu_compiler.__file__).read()
    for k in ("TPU_HOST_LOG_GRAPH_INPUTS", "TPU_HOST_DYNAMO_DIRECT", "TPU_HOST_DFLASH_DEFER_KV_WRITEBACK"):
        assert f'"{k}",' in src
    called = []
    monkeypatch.setattr(C, "log_census", lambda *a: called.append(a))
    tpu_compiler._census(None, None, "x")
    assert called == []
    monkeypatch.setenv("TPU_HOST_LOG_GRAPH_INPUTS", "100")
    tpu_compiler._census("g", "e", "x")
    assert called == [("g", "e", 100, "x")]


def test_host_only_envs_leave_the_compile_cache_key(monkeypatch):
    """The census flag and the host-only DYNAMO_DIRECT / DFLASH_DEFER_KV_WRITEBACK
    switches (they change how the host calls compiled programs, never what Dynamo
    traces) do not enter the compile env factors; a graph-affecting env does."""
    from vllm_torchtpu.compilation.tpu_compiler import _tpu_compile_env_factors

    names = ("TPU_HOST_LOG_GRAPH_INPUTS", "TPU_HOST_DYNAMO_DIRECT", "TPU_HOST_DFLASH_DEFER_KV_WRITEBACK")
    for k in names:
        monkeypatch.delenv(k, raising=False)
    base = _tpu_compile_env_factors()
    for k in names:
        monkeypatch.setenv(k, "1")
    assert _tpu_compile_env_factors() == base
    assert not set(names) & set(base)
    # Control: a graph-affecting flag does change the factors.
    monkeypatch.setenv("TPU_MINIMAX_M3_NORM_STACK", "0" if base.get("TPU_MINIMAX_M3_NORM_STACK") else "1")
    assert _tpu_compile_env_factors() != base


def test_source_keeps_real_attribute_names():
    """The placeholder name drops a buffer's leading underscore; the source (for ANCHOR_SKIP patterns) keeps it."""
    from vllm_torchtpu.compilation import graph_inputs_census as gic

    class _M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList(torch.nn.Module() for _ in range(2))
            for ly in self.layers:
                ly.register_buffer("_rx_copies", torch.ones(3))

        def forward(self, x):
            return x + self.layers[0]._rx_copies + self.layers[1]._rx_copies

    seen = []

    def backend(gm, ex):
        seen.append(gic.census(gm, ex))
        return gm.forward

    torch._dynamo.reset()
    torch.compile(_M(), backend=backend, fullgraph=True)(torch.zeros(3))
    c = seen[0]
    (group,) = [g[0] for g in c["groups"] if "rx_copies" in g[0]]
    assert "__rx_copies" not in group  # Dynamo's name lost the underscore
    assert c["sources"][group].endswith("._buffers['_rx_copies']")
    assert "['N']" in c["sources"][group]
