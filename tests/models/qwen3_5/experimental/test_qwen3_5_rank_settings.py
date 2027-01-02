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
"""Every setting that the ranks of the Qwen3.8-2.4T decode profile must agree
on comes from `VllmConfig`, never from the process environment: under vLLM's
Ray DP backend an engine actor gets only an allowlist of the driver's
environment (`vllm.ray.ray_env.get_env_vars_to_copy`), so ranks that read an
environment variable can disagree on collectives, buffer sizes or dtypes."""

import ast
from pathlib import Path

import pytest
from vllm.ray.ray_env import get_env_vars_to_copy

from tests.models.test_experimental_contract import _package_of, env_reads
from vllm_torchtpu import envs
from vllm_torchtpu.models import qwen3_5
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

# The decode profile's former environment variables, now decode paths of
# `tpu_decode_fast_paths` or the presence of `tpu_moe_exchange`.
REMOVED = (
    "TPU_MOE_RAGGED_A2A",
    "TPU_MOE_A2A_CAPACITY",
    "TPU_MOE_A2A_ROUTE_CAPACITY",
    "TPU_MOE_A2A_SC_DISPATCH",
    "TPU_MOE_A2A_FP8_DISPATCH",
    "TPU_MOE_A2A_FP8_COMBINE",
    "TPU_MOE_ROUTE_PLAN_KERNEL",
    "TPU_MOE_FUSED_EXPERT_MLP",
    "TPU_MOE_GMM_WEIGHT_LOOKAHEAD",
    "TPU_MOE_ROUTER_SOFTMAX_TOPK",
)
# Main's MoE variables: main's paths read them, the profile takes their
# values from `tpu_moe_exchange` (or, for the router top-k, from its path).
MAIN = (
    "TPU_MOE_SKIP_PADDED_TOKENS",
    "USE_MOE_SPARSE_CORE",
    "ONEHOT_MOE_PERMUTE_THRESHOLD",
    "TPU_MOE_OWNER_OUTPUT_MODE",
    "TPU_MOE_DENSE_EXPERT_THRESHOLD",
    "TPU_MOE_ROUTER_TOPK",
)
# Module constants that hold one of MAIN's values, read at import.
MAIN_CONSTANTS = {
    ("fused_moe_gmm", "_DENSE_EXPERT_THRESHOLD"),
    ("moe_routing", "_ROUTER_TOPK"),
}
# The envs modules whose attributes are environment variables.
_ENVS_MODULES = ("vllm_torchtpu.envs", "vllm.envs")
FOLDER = Path(qwen3_5.__file__).resolve().parent


def _environment_reads(tree: ast.AST, package: str = "") -> set[str]:
    """The environment variable names a module reads (`env_reads`): an envs
    module's attributes, names imported from one, and literal names handed to
    ``os.environ`` or ``os.getenv``; also ``module.constant`` pairs of
    MAIN_CONSTANTS, as ``module.constant``: read as an attribute of the module
    under any name or path, or imported by name."""
    names = set()
    for _, name, key in env_reads(tree, package):
        if key is not None:
            names.add(key)
        for module in _ENVS_MODULES:
            if name.startswith(f"{module}."):
                names.add(name.removeprefix(f"{module}.").partition(".")[0])
    modules = {module for module, _ in MAIN_CONSTANTS}
    # Local names bound to a module of MAIN_CONSTANTS, by the module's name.
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                module = alias.name.rpartition(".")[2]
                if alias.asname and module in modules:
                    aliases[alias.asname] = module
        elif isinstance(node, ast.ImportFrom):
            source = (node.module or "").rpartition(".")[2]
            for alias in node.names:
                if alias.name in modules:
                    aliases[alias.asname or alias.name] = alias.name
                elif (source, alias.name) in MAIN_CONSTANTS:
                    names.add(f"{source}.{alias.name}")
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        if isinstance(node.value, ast.Name):
            module = aliases.get(node.value.id, node.value.id)
        elif isinstance(node.value, ast.Attribute):
            module = node.value.attr
        else:
            continue
        if (module, node.attr) in MAIN_CONSTANTS:
            names.add(f"{module}.{node.attr}")
    return names


def test_the_read_finder_sees_each_form():
    code = """
import os
import vllm_torchtpu
import vllm_torchtpu.envs as envs
from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.envs import TPU_MOE_ROUTER_TOPK
from vllm_torchtpu.layers.core import fused_moe_gmm
from .... import envs as relative_envs
envs.TPU_MOE_SKIP_PADDED_TOKENS
tpu_envs.USE_MOE_SPARSE_CORE
TPU_MOE_ROUTER_TOPK
os.environ["TPU_MOE_A2A_CAPACITY"]
os.getenv("TPU_MOE_RAGGED_A2A")
os.environ.get("TPU_MOE_OWNER_OUTPUT_MODE")
vllm_torchtpu.envs.TPU_MOE_A2A_FP8_DISPATCH
relative_envs.TPU_MOE_ROUTE_PLAN_KERNEL
fused_moe_gmm._DENSE_EXPERT_THRESHOLD
"""
    package = "vllm_torchtpu.models.qwen3_5.experimental"
    assert _environment_reads(ast.parse(code), package) == {
        "TPU_MOE_SKIP_PADDED_TOKENS",
        "USE_MOE_SPARSE_CORE",
        "TPU_MOE_ROUTER_TOPK",
        "TPU_MOE_A2A_CAPACITY",
        "TPU_MOE_RAGGED_A2A",
        "TPU_MOE_OWNER_OUTPUT_MODE",
        "TPU_MOE_A2A_FP8_DISPATCH",
        "TPU_MOE_ROUTE_PLAN_KERNEL",
        "fused_moe_gmm._DENSE_EXPERT_THRESHOLD",
    }


@pytest.mark.parametrize(
    "code",
    [
        "import vllm_torchtpu.layers.adapter.moe_routing as routing\n"
        "routing._ROUTER_TOPK",
        "from vllm_torchtpu.layers.adapter import moe_routing as routing\n"
        "routing._ROUTER_TOPK",
        "from vllm_torchtpu.layers.adapter.moe_routing import _ROUTER_TOPK",
        "import vllm_torchtpu.layers.adapter.moe_routing\n"
        "vllm_torchtpu.layers.adapter.moe_routing._ROUTER_TOPK",
    ],
    ids=["aliased_module", "aliased_from_import", "imported_name", "module_path"],
)
def test_the_read_finder_sees_each_form_of_a_main_constant(code):
    assert _environment_reads(ast.parse(code)) == {"moe_routing._ROUTER_TOPK"}


def test_the_read_finder_skips_the_same_name_of_another_module():
    code = "import vllm_torchtpu.other as routing\nrouting._ROUTER_TOPK"
    assert _environment_reads(ast.parse(code)) == set()


@pytest.mark.parametrize(
    "path",
    sorted(FOLDER.rglob("*.py")),
    ids=lambda p: p.relative_to(FOLDER).as_posix(),
)
def test_the_profile_reads_no_rank_setting_from_the_environment(path):
    banned = {*REMOVED, *MAIN, *(f"{m}.{c}" for m, c in MAIN_CONSTANTS)}
    read = _environment_reads(ast.parse(path.read_text()), _package_of(path)) & banned
    assert not read, f"{path.relative_to(FOLDER)} reads {sorted(read)}"


@pytest.mark.parametrize("name", REMOVED)
def test_the_former_variables_are_gone(name):
    assert name not in envs.environment_variables
    assert name not in TpuPlatform.additional_env_vars


@pytest.mark.parametrize("name", [*REMOVED, *MAIN])
def test_ray_dp_engines_would_not_get_these_variables(monkeypatch, name):
    """What makes an environment switch unsafe for rank agreement: vLLM's Ray
    DP engine actors do not get it unless the user lists it."""
    monkeypatch.delenv("VLLM_RAY_EXTRA_ENV_VARS_TO_COPY", raising=False)
    monkeypatch.delenv("VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY", raising=False)
    monkeypatch.setenv(name, "1")
    assert name not in get_env_vars_to_copy(destination="test")
