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
"""TPU_DCP_LSE_SMALL_AG_MAX_TOKENS: the largest backbone step whose
reduce-scatter merge takes the Pallas lse all-gather (default 64; 96 adds the
80 / 96-token buckets).

Checked, reusing the served-merge harness of tests/kernels/test_dcp_lse_small_ag.py
(the whole DCP merge routing traced in one fullgraph forward with the token dim
marked dynamic, under the configuration's flags):

* the setting: default = the module constant, parsing, registered and
  compile-keyed; the gate is `tokens <= cap` at every compile size;
* the lse block at every size up to 96 keeps the kernel's whole-tile rule;
* with the cap at 96 and at the default, every compile size traces with the
  token dim symbolic and takes its path (48-96 -> the Pallas gather at 96);
* guard-free traces (as vLLM traces) partition the buckets cleanly: a trace at
  48 / 64 / 80 / 96 builds exactly those four, any other trace refuses all of
  them (no bucket inherits another's merge, no token count is pinned);
* the merge's lifted inputs (warmup on) are the same at 48 / 64 / 80 / 96 with
  the cap at 96, and the other paths lift a subset;
* positive control: an equality gate at 96 still fails the trace.
"""

import importlib.util
import pathlib

import pytest
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.kernels.experimental.small_collectives import all_gather
from vllm_torchtpu.layers.adapter import cp_mla_attention as cpm

_CAP = "TPU_DCP_LSE_SMALL_AG_MAX_TOKENS"
_HARNESS = pathlib.Path(__file__).resolve().parents[2] / "kernels"
_spec = importlib.util.spec_from_file_location(
    "_lse_small_ag_harness", _HARNESS / "test_dcp_lse_small_ag.py"
)
harness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(harness)
_CAP_BUCKETS = {48, 64, 80, 96}


def _expected_path(tokens, cap):
    if tokens <= 32:
        return None  # one of the decode exchanges
    if tokens <= cap:
        return ["rs+small_ag"]
    if tokens <= 256:
        return ["rs"]
    return ["chunked"]


def test_cap_setting_default_values_and_registration(monkeypatch):
    from vllm_torchtpu.compilation.tpu_compiler import _TPU_COMPILE_ENV_IGNORED

    monkeypatch.delenv(_CAP, raising=False)
    assert envs.TPU_DCP_LSE_SMALL_AG_MAX_TOKENS == cpm.LSE_SMALL_AG_MAX_TOKENS == 64
    monkeypatch.setenv(_CAP, "96")
    assert envs.TPU_DCP_LSE_SMALL_AG_MAX_TOKENS == 96
    monkeypatch.setenv(_CAP, "-1")
    with pytest.raises(ValueError):
        _ = envs.TPU_DCP_LSE_SMALL_AG_MAX_TOKENS
    assert _CAP in envs.environment_variables
    assert _CAP not in _TPU_COMPILE_ENV_IGNORED


@pytest.mark.parametrize("cap", [None, "64", "96", "0"])
def test_applies_up_to_the_cap_at_every_compile_size(monkeypatch, cap):
    for name, value in harness._FLAGS.items():
        monkeypatch.setenv(name, value)
    if cap is None:
        monkeypatch.delenv(_CAP, raising=False)
    else:
        monkeypatch.setenv(_CAP, cap)
    bound = 64 if cap is None else int(cap)
    for tokens in harness._config_sizes(monkeypatch):
        assert cpm.lse_small_ag_applies(tokens, harness._N) == (tokens <= bound), tokens


@pytest.mark.parametrize("tokens", [32, 48, 64, 80, 96])
def test_lse_block_keeps_the_kernel_tile_rule(tokens):
    # small_all_gather takes a flat f32 block of whole (8, LANES) tiles.
    assert (tokens * harness._H) % (8 * all_gather.LANES) == 0


@pytest.mark.parametrize("cap", [None, "96"], ids=["default", "cap96"])
def test_merge_traces_fullgraph_with_a_dynamic_token_dim_at_every_size(
    monkeypatch, cap
):
    """The changed call site (the gate inside
    merge_lse_partials_scatter_heads) traced with torch.compile(fullgraph=True)
    and the token dim marked dynamic, together with every other gate of the
    served merge routing, at every compile size, at the default cap and at 96."""
    if cap is None:
        monkeypatch.delenv(_CAP, raising=False)
    else:
        monkeypatch.setenv(_CAP, cap)
    bound = 64 if cap is None else int(cap)
    sizes = harness._config_sizes(monkeypatch)
    assert sizes == [4, 8, 16, 32, 48, 64, 80, 96, 128, 256, 512, 1024, 2048, 4096]
    for tokens, path in zip(sizes, harness._merge_trace(monkeypatch, sizes)):
        expected = _expected_path(tokens, bound)
        if expected is None:
            assert path in (["fused"], ["send"], ["a2a"]), (tokens, path)
        else:
            assert path == expected, (tokens, path)


@pytest.mark.parametrize("tokens", [4, 16, 32, 48, 64, 80, 96, 128, 256, 512, 4096])
def test_guard_free_traces_keep_the_cap_buckets_apart(monkeypatch, tokens):
    """With the cap at 96, a guard-free trace at 48 / 64 / 80 / 96 builds exactly
    those four buckets and any other trace refuses all four (shape_variants'
    own verdict), so the new 96 edge splits only the trace group above 64."""
    monkeypatch.setenv(_CAP, "96")
    sizes = harness._config_sizes(monkeypatch)
    ran, shape_env = harness._guard_free_shape_env(monkeypatch, tokens)
    expected = _expected_path(tokens, 96)
    assert expected is None or ran == expected, (tokens, ran)
    assert shape_env is not None
    built = {
        s for s in sizes if shape_variants.unsupported_reason(shape_env, s) is None
    }
    assert tokens in built, (tokens, sorted(built))
    if tokens in _CAP_BUCKETS:
        assert built == _CAP_BUCKETS, (tokens, sorted(built))
    else:
        assert not built & _CAP_BUCKETS, (tokens, sorted(built))


class _KeepRetainRank:
    """The harness's monkeypatch, except that the merge's real `_retain_rank`
    stays: it is what keeps the rank buffer lifted on every merge branch."""

    def __init__(self, monkeypatch):
        self._mp = monkeypatch

    def setattr(self, target, name, *args, **kwargs):
        if target is cpm and name == "_retain_rank":
            return None
        return self._mp.setattr(target, name, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._mp, name)


def _lifted_inputs(monkeypatch, tokens):
    """The merge graph's lifted tensors (placeholders other than the two
    arguments and size symbols), traced at `tokens` inside the warmup."""
    graphs = []

    def capture(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    with shape_variants.warmup():
        harness._merge_trace(_KeepRetainRank(monkeypatch), [tokens], backend=capture)
    names = set()
    for node in graphs[0].graph.nodes:
        if node.op != "placeholder":
            continue
        value = node.meta.get("example_value")
        if not isinstance(value, torch.Tensor):
            continue  # a size symbol
        if node.name.startswith(("l_output", "l_lse")):
            continue
        names.add(node.name)
    return names


def test_merge_lifted_inputs_match_across_the_cap_buckets(monkeypatch):
    monkeypatch.setenv(_CAP, "96")
    at = {t: _lifted_inputs(monkeypatch, t) for t in (16, 48, 64, 80, 96, 128, 2048)}
    assert at[48], at  # the Pallas gather lifts the rank and lane operands
    for t in (64, 80, 96):
        assert at[t] == at[48], (t, at)
    for t in (16, 128, 2048):
        assert at[t] <= at[48], (t, at)


def test_dynamic_trace_catches_an_equality_gate_at_96(monkeypatch):
    """Positive control at the new edge: an equality gate pins the token count."""
    monkeypatch.setenv(_CAP, "96")
    with pytest.raises(
        Exception, match="ConstraintViolation|specializ|marked as dynamic"
    ):
        harness._merge_trace(monkeypatch, [96], gate=lambda tokens, world: tokens == 96)
