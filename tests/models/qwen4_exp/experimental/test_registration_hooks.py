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
"""Lazy registration hooks in models/qwen4_exp/__init__.py and GCD sizing hook.

Verifies:
- register_kv_connectors() passes module_path & class_name and degrades cleanly
  on 1-arg connector_names stubs (paired with #4024).
- register_kv_group_size_hook() registers the lazy GCD hook path and degrades
  cleanly when vllm_torchtpu.kv_group_size lacks the hook API (paired with #4071).
- Neither hook imports models.qwen4_exp.experimental eagerly.
- TPUQwen4ExpConfig.verify_and_update_config() calls ensure_kv_group_size_rule()
  before hbm_pool_sizing() early returns.
"""

from __future__ import annotations

import os
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest import mock

import vllm_torchtpu.models.qwen4_exp as pkg
from vllm_torchtpu.distributed.kv_transfer import connector_names
from vllm_torchtpu.models.qwen4_exp.experimental import config as exp_config

_EXP = "vllm_torchtpu.models.qwen4_exp.experimental"


def test_register_kv_connectors_passes_module_path_and_class_name():
    calls: list[tuple[tuple, dict]] = []

    def stub(name, *, module_path=None, class_name=None):
        calls.append(((name,), {"module_path": module_path, "class_name": class_name}))

    with mock.patch.object(
        connector_names, "register_supported_tpu_kv_connector", stub, create=True
    ):
        pkg.register_kv_connectors()

    assert calls == [
        (
            ("Qwen4ExpRaidenConnector",),
            {
                "module_path": f"{_EXP}.pd_connector",
                "class_name": "Qwen4ExpRaidenConnector",
            },
        )
    ]


def test_register_kv_connectors_falls_back_to_one_arg_stub():
    calls: list[str] = []

    def legacy_stub(name):
        calls.append(name)

    with mock.patch.object(
        connector_names, "register_supported_tpu_kv_connector", legacy_stub, create=True
    ):
        pkg.register_kv_connectors()

    assert calls == ["Qwen4ExpRaidenConnector"]


def test_register_kv_group_size_hook_registers_path_and_degrades_when_absent(
    monkeypatch,
):
    recorded: list[tuple[tuple[str, ...], str]] = []
    fake_mod = ModuleType("vllm_torchtpu.kv_group_size")
    fake_mod.register_kv_group_size_hook = lambda archs, hook: recorded.append(
        (tuple(archs), hook)
    )
    monkeypatch.setitem(sys.modules, "vllm_torchtpu.kv_group_size", fake_mod)
    pkg.register_kv_group_size_hook()
    assert recorded == [(pkg.ARCHITECTURES, f"{_EXP}.config:ensure_kv_group_size_rule")]

    # When kv_group_size lacks register_kv_group_size_hook (or isn't present),
    # register_kv_group_size_hook() must be a silent no-op.
    empty_mod = ModuleType("vllm_torchtpu.kv_group_size")
    monkeypatch.setitem(sys.modules, "vllm_torchtpu.kv_group_size", empty_mod)
    pkg.register_kv_group_size_hook()

    monkeypatch.setitem(sys.modules, "vllm_torchtpu.kv_group_size", None)
    pkg.register_kv_group_size_hook()


def test_registration_hooks_do_not_import_experimental_eagerly():
    code = (
        "import sys\n"
        "import vllm_torchtpu.models.qwen4_exp as pkg\n"
        "pkg.register_kv_connectors()\n"
        "pkg.register_kv_group_size_hook()\n"
        f"assert not any(m == {_EXP!r} or m.startswith({_EXP + '.'!r}) "
        "for m in sys.modules), [m for m in sys.modules if 'experimental' in m]\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_verify_and_update_config_sets_kv_group_size_rule_before_hbm_pool_sizing(
    monkeypatch,
):
    from vllm_torchtpu.models.qwen4_exp.experimental import pool_layout

    order: list[str] = []
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace()),
        cache_config=SimpleNamespace(
            enable_prefix_caching=False,
            mamba_cache_mode="none",
            block_size=128,
        ),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        compilation_config=SimpleNamespace(splitting_ops=[]),
        additional_config={},
    )
    monkeypatch.setattr(
        exp_config.Qwen4ExpForCausalLMConfig,
        "verify_and_update_config",
        staticmethod(lambda c: order.append("base")),
    )
    monkeypatch.setattr(exp_config.plan, "bind", lambda c: None)
    monkeypatch.setattr(exp_config.plan, "value", lambda k: False)
    monkeypatch.setattr(exp_config, "validate_config", lambda c: None)
    monkeypatch.setattr(exp_config, "use_unified_pool", lambda: True)
    monkeypatch.setattr(
        pool_layout,
        "pooled_cache_specs",
        lambda c: (SimpleNamespace(block_size=512, page_bytes=512 * 1024), {}),
    )
    monkeypatch.setattr(exp_config, "_apply_tail_fold_unit", lambda *a: None)
    monkeypatch.setattr(
        exp_config,
        "ensure_kv_group_size_rule",
        lambda c: order.append("ensure_kv_group_size_rule"),
    )
    monkeypatch.setattr(
        exp_config,
        "hbm_pool_sizing",
        lambda c: order.append("hbm_pool_sizing") or True,
    )

    exp_config.TPUQwen4ExpConfig.verify_and_update_config(cfg)
    assert order == ["base", "ensure_kv_group_size_rule", "hbm_pool_sizing"]
