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
"""Ratchet tests guarding the shared-core extension-hook surface.

Existing hooks and registries are grandfathered below so additions require an
explicit, reviewed allowlist update and removals shrink the list automatically.
"""

from __future__ import annotations

import ast
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PKG_ROOT = _REPO_ROOT / "src" / "vllm_torchtpu"

# Packages whose `register*` helpers are local op/model/tool definitions rather
# than shared-core extension registries.
_EXCLUDED_REGISTRATION_DIRS = frozenset(
    {"kernels", "layers", "megakernel", "models", "roofline"}
)

_ALLOWED_CORE_REGISTRATIONS = frozenset(
    {
        "compilation/kernel_reload.py:register_builder",
        "compilation/shape_variants.py:register_deferred_compiler",
        "compilation/tpu_compiler.py:register_compile_cache_key",
        "core/mamba_checkpoint_retention.py:register_retained_checkpoint_mamba_spec",
        "core/runner_slot_mamba.py:register_runner_slot_mamba_spec",
        "core/spin_wait.py:register_wait_hooks",
        "distributed/dcp.py:register_kv_head_spanning_dcp_architectures",
        "distributed/dcp_architectures.py:register",
        "kv_cache_dtypes.py:register_model_kv_cache_dtype",
        "platforms/__init__.py:register_tpu_platform",
        "runner/model_adapters.py:register_model_adapter",
        "spec_decode/proposer_registry.py:register_draft_proposer",
        "tokenizers.py:register_tokenizers",
    }
)

_ALLOWED_MODEL_HOOKS = frozenset(
    {
        "after_warmup",
        "before_capture",
        "get_model_all_reduce",
        "on_kv_cache_config",
        "on_load",
        "precompile",
        "profile_in_warmup",
        "sample_verify_chunk",
        "skip_verify_precompile",
        "try_forward",
        "verify_logits",
        "warmup_failure_is_fatal",
    }
)

_ALLOWED_MODEL_ADAPTER_METHODS = frozenset(
    {
        "begin_step",
        "bind_draft",
        "bind_model",
        "build_attention_metadata",
        "dummy_run",
        "get_kv_cache_spec",
        "initialize_kv_cache",
        "kv_cache_memory_budget",
        "precompile_fused_inputs",
        "prepare_inputs",
    }
)

_ALLOWED_SHARED_FEATURE_MODULES = frozenset(
    {
        "batched_rpa_kernel_module",
        "gdn_kernel_module",
        "moe_exchange_module",
        "moe_router_topk_module",
    }
)

_DISALLOWED_MODEL_CONNECTOR_BASES = frozenset(
    {
        "KVConnectorBase_V1",
        "MultiConnector",
        "TPUConnector",
        "TPUMultiConnector",
        "TPURaidenConnector",
        "TPURaidenConnectorScheduler",
        "TPURaidenConnectorWorker",
        "TPURaidenOffloadingConnector",
    }
)


def _top_level_registrations(
    pkg_root: Path, excluded_dirs: frozenset[str] = _EXCLUDED_REGISTRATION_DIRS
) -> set[str]:
    found: set[str] = set()
    for path in sorted(pkg_root.rglob("*.py")):
        rel = path.relative_to(pkg_root)
        if rel.parts and rel.parts[0] in excluded_dirs:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                node.name == "register" or node.name.startswith("register_")
            ):
                found.add(f"{rel.as_posix()}:{node.name}")
    return found


def _class_methods(path: Path, class_name: str) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return {
                item.name
                for item in node.body
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                and not item.name.startswith("__")
            }
    raise AssertionError(f"Class {class_name!r} not found in {path}")


def _class_module_fields(path: Path, class_name: str) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return {
                item.target.id
                for item in node.body
                if isinstance(item, ast.AnnAssign)
                and isinstance(item.target, ast.Name)
                and item.target.id.endswith("_module")
            }
    raise AssertionError(f"Class {class_name!r} not found in {path}")


class _ConnectorSubclassFinder(ast.NodeVisitor):
    """Finds classes inheriting from disallowed KV-connector base names."""

    def __init__(self, rel_path: str, disallowed: frozenset[str]) -> None:
        self._rel_path = rel_path
        self._disallowed = disallowed
        self._scopes: list[dict[str, str]] = [{}]
        self.hits: list[str] = []

    def _resolve(self, name: str) -> str:
        for scope in reversed(self._scopes):
            if name in scope:
                return scope[name]
        return name

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.name != "*":
                self._scopes[-1][alias.asname or alias.name] = alias.name

    def _visit_scoped(self, node: ast.AST) -> None:
        self._scopes.append({})
        self.generic_visit(node)
        self._scopes.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_scoped(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_scoped(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for base in node.bases:
            if isinstance(base, ast.Name):
                resolved = self._resolve(base.id)
            elif isinstance(base, ast.Attribute):
                resolved = base.attr
            else:
                continue
            if resolved in self._disallowed:
                self.hits.append(
                    f"{self._rel_path}:{node.lineno}:{node.name}({resolved})"
                )
        self._scopes[-1][node.name] = node.name
        self._visit_scoped(node)


def _model_connector_subclasses(
    models_root: Path, disallowed: frozenset[str] = _DISALLOWED_MODEL_CONNECTOR_BASES
) -> list[str]:
    hits: list[str] = []
    for path in sorted(models_root.rglob("*.py")):
        rel = path.relative_to(models_root).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        finder = _ConnectorSubclassFinder(rel, disallowed)
        finder.visit(tree)
        hits.extend(finder.hits)
    return hits


def _format_ratchet_diff(
    label: str, actual: set[str], allowed: frozenset[str], guidance: str
) -> str:
    added = sorted(actual - allowed)
    removed = sorted(allowed - actual)
    parts = [f"{label} allowlist mismatch in {Path(__file__).name}:"]
    if added:
        parts.append(f"  Added (unexpected): {added}. {guidance}")
    if removed:
        parts.append(
            f"  Removed (stale allowlist entry): {removed}. Delete from the allowlist."
        )
    return "\n".join(parts)


def test_core_registration_hooks_match_allowlist() -> None:
    actual = _top_level_registrations(_PKG_ROOT)
    assert actual == _ALLOWED_CORE_REGISTRATIONS, _format_ratchet_diff(
        "Shared-core register*",
        actual,
        _ALLOWED_CORE_REGISTRATIONS,
        "Keep distributed/ and offload/ capabilities in shared code behind a "
        "default-off option; update this allowlist only after review confirms a new "
        "registry belongs in the shared core.",
    )


def test_model_hooks_and_adapter_match_allowlist() -> None:
    adapters_path = _PKG_ROOT / "runner" / "model_adapters.py"
    hooks = _class_methods(adapters_path, "ModelHooks")
    assert hooks == _ALLOWED_MODEL_HOOKS, _format_ratchet_diff(
        "ModelHooks",
        hooks,
        _ALLOWED_MODEL_HOOKS,
        "Prefer SharedFeatures flags or upstream ModelState alignment; update this "
        "allowlist only after review confirms a new runner hook is required.",
    )
    adapter = _class_methods(adapters_path, "ModelAdapter")
    assert adapter == _ALLOWED_MODEL_ADAPTER_METHODS, _format_ratchet_diff(
        "ModelAdapter",
        adapter,
        _ALLOWED_MODEL_ADAPTER_METHODS,
        "Keep runner adapters aligned with upstream ModelState; avoid bespoke "
        "runner-loop methods.",
    )


def test_shared_features_module_swaps_match_allowlist() -> None:
    features_path = _PKG_ROOT / "model_features.py"
    actual = _class_module_fields(features_path, "SharedFeatures")
    assert actual == _ALLOWED_SHARED_FEATURE_MODULES, _format_ratchet_diff(
        "SharedFeatures *_module",
        actual,
        _ALLOWED_SHARED_FEATURE_MODULES,
        "Do not add *_module swaps outside temporary kernel copies; put shared "
        "exchange and transport logic in shared code behind a default-off flag.",
    )


def test_models_do_not_subclass_kv_connectors() -> None:
    hits = _model_connector_subclasses(_PKG_ROOT / "models")
    assert hits == [], (
        "KV connectors stay in the shared core (distributed/kv_transfer/ and "
        f"offload/); found subclasses under models/: {hits}"
    )


def test_ratchet_helpers_catch_violations(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    (pkg / "distributed").mkdir(parents=True)
    (pkg / "models" / "demo").mkdir(parents=True)
    (pkg / "distributed" / "hook.py").write_text(
        "def register_model_connector():\n    pass\n", encoding="utf-8"
    )
    (pkg / "models" / "demo" / "ok.py").write_text(
        "def register():\n    pass\n", encoding="utf-8"
    )
    assert _top_level_registrations(pkg) == {
        "distributed/hook.py:register_model_connector"
    }

    mod = pkg / "sample.py"
    mod.write_text(
        "class S:\n"
        "    ok_flag: bool = False\n"
        "    extra_module: str = ''\n"
        "    def keep(self): pass\n"
        "    async def added(self): pass\n",
        encoding="utf-8",
    )
    assert _class_module_fields(mod, "S") == {"extra_module"}
    assert _class_methods(mod, "S") == {"keep", "added"}
    diff = _format_ratchet_diff(
        "S", {"keep", "added"}, frozenset({"keep", "stale"}), "fix"
    )
    assert "added" in diff and "stale" in diff

    (pkg / "models" / "demo" / "bad.py").write_text(
        "from x import TPURaidenConnector as _Base\n"
        "class A(KVConnectorBase_V1): pass\n"
        "class B(mod.TPUMultiConnector): pass\n"
        "class C(_Base): pass\n"
        "class Good(object): pass\n"
        "def f():\n"
        "    from x import TPUConnector as Local\n"
        "def g():\n"
        "    class Local: pass\n"
        "    class AlsoGood(Local): pass\n",
        encoding="utf-8",
    )
    assert _model_connector_subclasses(pkg / "models") == [
        "demo/bad.py:2:A(KVConnectorBase_V1)",
        "demo/bad.py:3:B(TPUMultiConnector)",
        "demo/bad.py:4:C(TPURaidenConnector)",
    ]
