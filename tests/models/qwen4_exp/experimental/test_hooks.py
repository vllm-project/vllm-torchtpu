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
"""Registration hook of experimental Qwen3.8-Flash."""

from unittest import mock

import pytest

# TODO(DRZDONG): drop this guard once #2608, #2627, #3221, #3380, #3566, #4192 are on
# main. Until then the shared code this module needs is missing there and the module is
# skipped.
try:
    from vllm_torchtpu.compilation.graph_fingerprint import (
        mark_rank_dependent,  # noqa: F401
    )
    from vllm_torchtpu.compilation.tpu_compiler import (
        register_compile_cache_key,  # noqa: F401
    )
    from vllm_torchtpu.runner.model_adapters import ModelHooks  # noqa: F401
    from vllm_torchtpu.spec_decode import proposer_registry  # noqa: F401
    from vllm_torchtpu.spec_decode.utils import DraftColumns  # noqa: F401
    from vllm_torchtpu.worker import cpu_pinning  # noqa: F401
except ImportError:
    pytest.skip(
        "needs #2608, #2627, #3221, #3380, #3566, #4192 (not on main yet)",
        allow_module_level=True,
    )

from vllm_torchtpu.models.qwen4_exp.experimental import hooks


def test_register_runtime_registers_runner_extensions():
    with (
        mock.patch(
            "vllm_torchtpu.compilation.tpu_compiler.register_compile_cache_key"
        ) as cache_key,
        mock.patch(
            "vllm_torchtpu.spec_decode.proposer_registry.register_draft_proposer"
        ) as draft_proposer,
        mock.patch(
            "vllm_torchtpu.models.qwen4_exp.experimental.runner.metadata."
            "_install_block_table_version"
        ) as block_table_version,
    ):
        hooks.register_runtime()
    owners = {c.args[0]: c.kwargs for c in cache_key.call_args_list}
    assert set(owners) == {"qwen4_exp"}
    draft_archs, make_draft = draft_proposer.call_args.args
    assert tuple(draft_archs) == ("Qwen4ExpMTP",)
    assert make_draft is hooks._make_draft_proposer
    block_table_version.assert_called_once_with()
    # The registry calls env_factors(vllm_config).
    factors = owners["qwen4_exp"]["env_factors"](None)
    assert {"model_plan", "model_plan_features"} <= set(factors)
    # The megakernel options are plan features, hashed with the rest.
    assert "VLLM_TPU_MK_DRAFT" in factors["model_plan_features"]


def test_setup_binds_the_plan_then_registers_the_runtime():
    order = []
    with (
        mock.patch.object(
            hooks.plan, "bind", side_effect=lambda cfg: order.append(("bind", cfg))
        ),
        mock.patch.object(
            hooks, "register_runtime", side_effect=lambda: order.append("runtime")
        ),
    ):
        hooks.setup_runner("cfg")
    assert order == [("bind", "cfg"), "runtime"]


def test_setup_runs_first_in_the_runner_init():
    """The stock runner runs the registered setup before anything else."""
    from vllm_torchtpu.runner import model_adapters
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    order = []

    def setup(cfg):
        order.append("setup")
        raise _Stop

    cfg = mock.MagicMock()
    cfg.model_config.architecture = hooks.QWEN4_EXP_ARCHITECTURES[0]
    with (
        mock.patch.dict(model_adapters._FACTORIES),
        mock.patch.dict(model_adapters._SETUPS),
        pytest.raises(_Stop),
    ):
        model_adapters.register_model_adapter(
            hooks.QWEN4_EXP_ARCHITECTURES, hooks.make_adapter, setup=setup
        )
        TPUModelRunner(cfg, None, profiler_rank=0, profiler_world_size=1)
    assert order == ["setup"]


class _Stop(Exception):
    pass
