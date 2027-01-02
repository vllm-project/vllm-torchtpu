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
"""Load-time selection and forward wiring of the small-batch MoE scores entry."""

import json
import os
import re
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import router_topk as router_kernel
from vllm_torchtpu.layers.adapter import fused_moe_ep
from vllm_torchtpu.layers.adapter.quantization import fp8
from vllm_torchtpu.layers.adapter.quantization import moe_lowtok_scores as scores
from vllm_torchtpu.layers.core import fused_moe_gmm

pytestmark = pytest.mark.cpu_test


class _Layer(torch.nn.Module):
    """A stand-in MoE layer: a module, so prebuild can register a placed
    layer's copy tables on it as buffers."""

    def __init__(self, **attrs):
        super().__init__()
        for name, value in attrs.items():
            setattr(self, name, value)


def make_layer(experts=64, hidden=512, inter=256, use_ep=True):
    def meta(*shape, dtype=torch.float8_e4m3fn):
        return torch.empty(shape, dtype=dtype, device="meta")

    return _Layer(
        layer_name="model.layers.0.mlp.experts",
        hidden_size=hidden,
        global_num_experts=512,
        renormalize=True,
        custom_routing_function=None,
        scoring_func="softmax",
        e_score_correction_bias=None,
        use_grouped_topk=False,
        num_expert_group=1,
        topk_group=1,
        routed_scaling_factor=1.0,
        apply_router_weight_on_input=False,
        moe_config=SimpleNamespace(
            experts_per_token=10,
            ep_size=8,
            in_dtype=torch.bfloat16,
            is_sequence_parallel=False,
            moe_parallel_config=SimpleNamespace(use_ep=use_ep, pcp_size=1),
        ),
        w13_weight=meta(experts, hidden, 2 * inter),
        w2_weight=meta(experts, inter, hidden),
        w13_weight_scale_inv=meta(experts, 1, 1, 2 * inter, dtype=torch.float32),
        w2_weight_scale_inv=meta(experts, 1, 1, hidden, dtype=torch.float32),
        _experts_start=torch.tensor(192, dtype=torch.int32),
        _lowtok_has_copies=False,
    )


def method(owner=None):
    return SimpleNamespace(owner=owner)


@pytest.fixture(autouse=True)
def _tpu7x(monkeypatch):
    """The kernel's admission reads the chip (an FP8 x FP8 matmul); the tests
    see a TPU7x, the chip the rule arms the kernel on."""
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)


@pytest.fixture(autouse=True)
def _unarmed(monkeypatch):
    """No model rule has set a row cap, and the armed row cap starts unset;
    both are restored after each test."""
    monkeypatch.setattr(fused_moe_gmm, "_LOWTOK_ROW_CAPS", {})
    monkeypatch.setattr(fused_moe_gmm, "_MOE_LOWTOK_MAX_TOKENS", 0)


def _statics(**kw):
    """The scores op body's OpStatics keywords: unarmed, the "sort" router and
    fused_moe_func's options off, unless given."""
    return {
        "max_tokens": 0,
        "router": "sort",
        "use_sparse_core": False,
        "skip_padded_tokens": False,
        "onehot_moe_permute_threshold": 0,
        "topk_weights_float32": False,
        "gmm_rhs_stream": False,
        "gmm_tuned_fp8_moe": False,
        **kw,
    }


@pytest.fixture
def enabled(monkeypatch):
    """A model rule set the EP8 cap, as the Qwen3.5 rule does."""
    monkeypatch.setattr(fused_moe_gmm, "_LOWTOK_ROW_CAPS", {8: 448})
    monkeypatch.setattr(
        scores, "enable_pipelined_collective_and_compute", lambda: False
    )
    monkeypatch.setattr(scores, "_LAYERS", [])
    monkeypatch.setattr(
        fused_moe_ep, "fused_moe_ep_supported", lambda m: m.owner == "v2"
    )
    op = Mock(name="op")
    monkeypatch.setattr(scores, "_build_op", Mock(return_value=op))
    return op


def _logs(monkeypatch):
    logs = SimpleNamespace(warning=Mock(), info=Mock())
    monkeypatch.setattr(scores.logger, "warning", logs.warning)
    monkeypatch.setattr(scores.logger, "info", logs.info)
    return logs


@pytest.mark.parametrize("caps", [{}, {4: 448}], ids=["no_rule", "other_ep_size"])
def test_disabled_builds_and_logs_nothing(monkeypatch, caps):
    """Without a cap for the layer's expert-parallel size (8 here) the layer
    keeps the default MoE path and is not recorded."""
    monkeypatch.setattr(fused_moe_gmm, "_LOWTOK_ROW_CAPS", caps)
    monkeypatch.setattr(scores, "_LAYERS", [])
    logs = _logs(monkeypatch)
    assert scores.prebuild(method(), make_layer(use_ep=False), "gelu") is None
    scores.log_summary()
    assert scores._LAYERS == []
    logs.warning.assert_not_called()
    logs.info.assert_not_called()


def test_prebuild_gives_every_layer_the_copy_flag(monkeypatch):
    """The FP8 forward reads the flag directly on every layer it loads, one
    the rule leaves on the default MoE path included."""
    layer = make_layer()
    del layer._lowtok_has_copies
    assert scores.prebuild(method(), layer, "silu") is None
    assert layer._lowtok_has_copies is False


def test_plain_softmax_router_moves_into_the_kernel(enabled):
    """Without a placement table every local slot is a primary, so the op's
    grouped fallback gets no bound (expert_placement.primary_experts)."""
    assert scores.prebuild(method(), make_layer(), "silu") is enabled
    scores._build_op.assert_called_once_with(10, None)


def test_v3_at_dp8_tp1_keeps_the_kernel_off_with_one_warning(enabled, monkeypatch):
    """Under MOE_FUSED_EP_KERNEL_IMPL=v3 at DP8 x TP1 the 448-row cap does not
    reach v3's gate across the node (8 x 63 rows), so the kernel stays off on
    every layer with one warning, and v3's check at weight load then sees no
    cap instead of raising."""
    from vllm_torchtpu.layers.adapter import fused_moe_ep_v3

    monkeypatch.setenv("USE_MOE_FUSED_EP_KERNEL", "1")
    monkeypatch.setenv("MOE_FUSED_EP_KERNEL_IMPL", "v3")
    monkeypatch.setattr(fused_moe_ep_v3, "_tensor_parallel_size", lambda: 1)
    warning_once = Mock()
    monkeypatch.setattr(scores.logger, "warning_once", warning_once)
    for _ in range(2):
        assert scores.prebuild(method(), make_layer(), "silu") is None
    assert scores.armed_max_tokens() == 0
    assert scores._LAYERS == []
    first, second = warning_once.call_args_list
    assert first == second
    message = first.args[0] % first.args[1:]
    assert "up to 448 rows across the node" in message
    assert "(512 across the node)" in message
    fused_moe_ep_v3.check_kernel_threshold(
        ep=8, tp=1, lowtok_cap=scores.armed_max_tokens()
    )


@pytest.mark.parametrize(
    "layer, activation, match",
    [
        (make_layer(use_ep=False), "silu", "expert parallelism"),
        (make_layer(experts=129), "silu", "envelope"),
        (make_layer(inter=128), "silu", "envelope"),
        (make_layer(), "gelu", "envelope"),
    ],
)
def test_layer_the_kernel_cannot_serve_is_reported_at_the_summary(
    enabled, monkeypatch, layer, activation, match
):
    """The kernel is on by rule, so a layer it cannot serve keeps the default
    MoE path and is named in a warning."""
    warning = Mock()
    monkeypatch.setattr(scores.logger, "warning", warning)
    assert scores.prebuild(method(), layer, activation) is None
    scores.log_summary()
    (message, *args), _ = warning.call_args
    assert re.search(f"cannot serve.*{match}", message % tuple(args))


def test_layer_a_fused_path_owns_is_declined_not_refused(enabled, monkeypatch):
    """A layer the kernel cannot serve but fused EP v2 owns is counted as
    declined in the summary line, not warned about as unservable."""
    logs = _logs(monkeypatch)
    scores.prebuild(method("v2"), make_layer(use_ep=False), "silu")
    scores.log_summary()
    logs.warning.assert_not_called()
    (message, *args), _ = logs.info.call_args
    line = message % tuple(args)
    assert "0/1 MoE layers armed" in line
    assert "1 x the fused EP kernel owns the layer" in line


def _weight_processing(monkeypatch, v3_eligible=False):
    """VllmFp8MoEMethodTPU.process_weights_after_loading's collaborators
    stubbed: the weight processing, the entry's prebuild, adaptive fused MoE,
    fused EP v2's and v3's prebuild (v3 marks the layer ``v3_eligible``) and
    the small collectives. Returns the method, the layer and the stubs."""
    from vllm_torchtpu.layers.adapter import (
        fused_moe_ep,
        fused_moe_ep_v3,
        small_all_reduce_op,
    )

    w13 = torch.zeros(4, 128, 512, dtype=torch.float8_e4m3fn)
    w2 = torch.zeros(4, 256, 128, dtype=torch.float8_e4m3fn)
    s13, s2 = torch.ones(4, 1, 1, 512), torch.ones(4, 1, 1, 128)
    monkeypatch.setattr(
        fp8,
        "_process_fp8_moe_weights",
        lambda layer, **kw: (w13, s13, w2, s2, "float8_e4m3fn", None),
    )
    monkeypatch.setattr(fp8.moe_routing, "validate_linear_ep_placement", Mock())
    monkeypatch.setattr(fp8.moe_routing, "register_experts_start_buffer", Mock())
    # With an engine config the removed call would build the collectives.
    import vllm.config

    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", object)
    small_ar = Mock(name="small_all_reduce_op.prebuild")
    monkeypatch.setattr(small_all_reduce_op, "prebuild", small_ar)
    adaptive = Mock(name="prebuild_adaptive_fused_moe")
    monkeypatch.setattr(fp8.adaptive_moe, "prebuild_adaptive_fused_moe", adaptive)
    entry = Mock(name="moe_lowtok_scores.prebuild", return_value=None)
    monkeypatch.setattr(fp8.moe_lowtok_scores, "prebuild", entry)
    v2 = Mock(name="fused_moe_ep.prebuild_fused_moe_ep", return_value=None)
    monkeypatch.setattr(fused_moe_ep, "prebuild_fused_moe_ep", v2)
    register_bias = Mock(name="fused_moe_ep.register_score_bias_buffer")
    monkeypatch.setattr(fused_moe_ep, "register_score_bias_buffer", register_bias)

    def v3_prebuild(layer, **kw):
        layer._tpu_fused_ep_eligible = v3_eligible

    v3 = Mock(name="fused_moe_ep_v3.prebuild_fused_moe_ep", side_effect=v3_prebuild)
    monkeypatch.setattr(fused_moe_ep_v3, "prebuild_fused_moe_ep", v3)
    method = object.__new__(fp8.VllmFp8MoEMethodTPU)
    method.moe = SimpleNamespace(has_bias=False)
    method.quant_config = SimpleNamespace(is_checkpoint_fp8_serialized=True)
    method.weight_block_size = None
    method.weight_scale_name = "weight_scale_inv"
    method._resolve_tpu_activation = lambda layer: "silu"
    method._prebuild_grouped_path = Mock(name="_prebuild_grouped_path")
    layer = fp8.RoutedExperts.__new__(fp8.RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.renormalize = True
    layer.moe_config = SimpleNamespace(
        experts_per_token=2, moe_parallel_config=SimpleNamespace(use_ep=True)
    )
    return SimpleNamespace(
        method=method,
        layer=layer,
        small_ar=small_ar,
        adaptive=adaptive,
        entry=entry,
        v2=v2,
        v3=v3,
        register_bias=register_bias,
    )


@pytest.mark.parametrize("impl", [None, "v3", "adaptive"])
def test_fp8_weight_processing_prebuilds_the_entry_except_under_adaptive(
    monkeypatch, impl
):
    """process_weights_after_loading prebuilds the few-token scores entry for a
    layer the grouped path or fused EP serves, but not under adaptive fused
    MoE, which serves every step: arming there would set the cap and allocate
    copy tables that nothing reads. It does not build the small collectives
    either; the runner builds them once after the models load."""
    if impl is not None:
        monkeypatch.setenv("MOE_FUSED_EP_KERNEL_IMPL", impl)
    h = _weight_processing(monkeypatch)
    method, layer, adaptive, entry = h.method, h.layer, h.adaptive, h.entry
    method.process_weights_after_loading(layer)
    h.small_ar.assert_not_called()
    if impl == "adaptive":
        adaptive.assert_called_once()
        entry.assert_not_called()
        method._prebuild_grouped_path.assert_not_called()
        assert method._moe_lowtok_scores_op is None
    else:
        adaptive.assert_not_called()
        entry.assert_called_once_with(method, layer, "silu")
        method._prebuild_grouped_path.assert_called_once_with(layer, "silu")


@pytest.mark.parametrize("eligible", [False, True], ids=["refused", "eligible"])
def test_fp8_weight_processing_arms_fused_ep_v3_and_not_v2(monkeypatch, eligible):
    """Under MOE_FUSED_EP_KERNEL_IMPL=v3, process_weights_after_loading builds
    v3's op for the layer, copies the layer's eligibility mark onto the method
    (fused_moe_ep_supported and supports_internal_mk ask the method), clears
    v2's op and neither prebuilds v2 nor stages v2's score bias."""
    from vllm_torchtpu.layers.adapter import fused_moe_ep

    monkeypatch.setenv("MOE_FUSED_EP_KERNEL_IMPL", "v3")
    monkeypatch.setattr(fp8, "enable_pipelined_collective_and_compute", lambda: False)
    h = _weight_processing(monkeypatch, v3_eligible=eligible)
    setattr(h.method, fused_moe_ep.FUSED_MOE_EP_OP_ATTR, "stale")
    h.method.process_weights_after_loading(h.layer)
    h.v3.assert_called_once_with(h.layer, topk=2, renormalize=True, activation="silu")
    assert h.method._tpu_fused_ep_eligible is eligible
    assert getattr(h.method, fused_moe_ep.FUSED_MOE_EP_OP_ATTR) is None
    h.v2.assert_not_called()
    h.register_bias.assert_not_called()


def test_fp8_weight_processing_refuses_fused_ep_v3_with_chunk_pipelining(
    monkeypatch,
):
    """Fused EP v3 and MoE chunk pipelining both own the expert-parallel
    exchange, so the load refuses the pair before v3 is built."""
    monkeypatch.setenv("MOE_FUSED_EP_KERNEL_IMPL", "v3")
    monkeypatch.setattr(fp8, "enable_pipelined_collective_and_compute", lambda: True)
    h = _weight_processing(monkeypatch)
    with pytest.raises(ValueError, match="both claim the expert-parallel exchange"):
        h.method.process_weights_after_loading(h.layer)
    h.v3.assert_not_called()


def test_routing_moe_arms_neither_entry(enabled, monkeypatch):
    """Under TPU_USE_ROUTING_MOE routing_moe serves every step of the layer
    before either entry is reached (apply_monolithic), so prebuild arms
    nothing: no op, no row cap (it enters the compile key) and no summary
    line counting the layer as armed."""
    monkeypatch.setenv("TPU_USE_ROUTING_MOE", "1")
    logs = _logs(monkeypatch)
    layer = make_layer()
    del layer._lowtok_has_copies
    assert scores.prebuild(method(), layer, "silu") is None
    assert layer._lowtok_has_copies is False
    scores._build_op.assert_not_called()
    assert scores.armed_max_tokens() == 0
    assert scores._LAYERS == []
    scores.log_summary()
    logs.info.assert_not_called()
    logs.warning.assert_not_called()


@pytest.mark.parametrize(
    "use_ep, line",
    [
        (True, "moe_lowtok: 1/1 MoE layers armed (scores 1, ids 0)"),
        (False, "moe_lowtok: 0/1 MoE layers armed (scores 0, ids 0); 1 x the "),
    ],
    ids=["entry-armed", "no-entry"],
)
def test_fused_ep_v3_owns_only_a_layer_without_an_entry(
    enabled, monkeypatch, use_ep, line
):
    """Fused EP v3 takes the steps at or above its row gate and the armed
    entry serves the steps below it, so the summary counts such a layer as
    armed; a v3 layer without an entry is the fused kernel's."""
    from vllm_torchtpu.layers.adapter import fused_moe_ep_v3

    monkeypatch.setattr(
        fused_moe_ep_v3, "fused_moe_ep_supported", lambda m: m.owner == "v3"
    )
    logs = _logs(monkeypatch)
    scores.prebuild(method("v3"), make_layer(use_ep=use_ep), "silu")
    scores.log_summary()
    logs.warning.assert_not_called()
    (message, *args), _ = logs.info.call_args
    assert (message % tuple(args)).startswith(line)


@pytest.mark.parametrize(
    "option, value",
    [
        ("custom_routing_function", lambda **kw: None),
        ("scoring_func", "sigmoid"),
        ("renormalize", False),
        ("e_score_correction_bias", torch.zeros(512)),
        ("use_grouped_topk", True),
        ("hash_indices_table", torch.zeros(8, 10)),
        ("routed_scaling_factor", 2.5),
        ("apply_router_weight_on_input", True),
    ],
)
def test_routing_the_kernel_does_not_reproduce_keeps_the_ids_entry(
    enabled, option, value
):
    layer = make_layer()
    setattr(layer, option, value)
    if option == "use_grouped_topk":
        layer.num_expert_group, layer.topk_group = 8, 4
    assert scores.prebuild(method(), layer, "silu") is None


@pytest.mark.parametrize("reader", ["none", "routed_experts", "routing_counts"])
def test_route_readers_keep_the_ids_entry(enabled, monkeypatch, reader):
    """Routed-experts capture and routing counts record the experts
    `moe_routing.route` picks, and the scores op never calls it, so with
    either on the layer keeps the routed-ids entry, whose grouped path
    routes through route(); with neither the scores entry arms."""
    config = SimpleNamespace(
        aux_output_config=SimpleNamespace(enabled=reader == "routed_experts"),
        additional_config=(
            {"tpu_moe_routing_counts_dir": "counts"}
            if reader == "routing_counts"
            else {}
        ),
    )
    monkeypatch.setattr(scores, "get_current_vllm_config_or_none", lambda: config)
    info = Mock()
    monkeypatch.setattr(scores.logger, "info", info)
    op = scores.prebuild(method(), make_layer(), "silu")
    scores.log_summary()
    line = info.call_args.args[0] % info.call_args.args[1:]
    if reader == "none":
        assert op is enabled
        assert line.startswith("moe_lowtok: 1/1 MoE layers armed (scores 1, ids 0)")
    else:
        assert op is None
        assert line.startswith("moe_lowtok: 1/1 MoE layers armed (scores 0, ids 1)")
        assert "the experts route() picks" in line


@pytest.mark.parametrize("config", ["no_capture_field", "no_config"])
def test_the_capture_setting_is_read_directly(enabled, monkeypatch, config):
    """The capture setting is read as the capturer reads it, so a config
    without `aux_output_config` raises rather than arming the scores entry
    unseen; with no current config the check is skipped and the entry arms."""
    missing = config == "no_capture_field"
    value = SimpleNamespace(additional_config={}) if missing else None
    monkeypatch.setattr(scores, "get_current_vllm_config_or_none", lambda: value)
    if missing:
        with pytest.raises(AttributeError, match="aux_output_config"):
            scores.prebuild(method(), make_layer(), "silu")
    else:
        assert scores.prebuild(method(), make_layer(), "silu") is enabled


@pytest.mark.parametrize("option", ["chunk_pipelining", "fp8_all_gather"])
def test_rank_local_router_input_keeps_the_ids_entry(enabled, monkeypatch, option):
    """With either option the FP8 method owns the DP exchange, so vLLM leaves
    the router input rank-local and only the grouped path gathers it: the
    scores entry is declined and the routed-ids entry (inside the grouped
    path, after its gather) stays armed."""
    if option == "chunk_pipelining":
        monkeypatch.setattr(
            scores, "enable_pipelined_collective_and_compute", lambda: True
        )
    else:
        monkeypatch.setenv("TPU_MOE_FP8_ALL_GATHER", "1")
    info = Mock()
    monkeypatch.setattr(scores.logger, "info", info)
    assert scores.prebuild(method(), make_layer(), "silu") is None
    scores.log_summary()
    line = info.call_args.args[0] % info.call_args.args[1:]
    assert line.startswith("moe_lowtok: 1/1 MoE layers armed (scores 0, ids 1)")
    assert "keeps the router input rank-local" in line


def test_fp8_all_gather_forward_gathers_before_the_grouped_kernel(enabled, monkeypatch):
    """At DP > 1 with TPU_MOE_FP8_ALL_GATHER, vLLM skips its dispatch and
    combine. The layer must reach pipelined_fused_moe_gmm, which gathers the
    rows across DP ranks and reduce-scatters the output, not the scores op,
    which would compute this rank's rows against its own experts only."""
    monkeypatch.setenv("TPU_MOE_FP8_ALL_GATHER", "1")
    monkeypatch.setenv("TPU_MOE_SKIP_PADDED_TOKENS", "0")
    monkeypatch.setattr(fp8, "enable_pipelined_collective_and_compute", lambda: False)
    monkeypatch.setattr(scores, "apply", Mock(return_value="lowtok"))
    monkeypatch.setattr(fp8.moe_routing, "route", Mock(return_value=(None, None)))
    monkeypatch.setattr(fp8, "pipelined_fused_moe_gmm", Mock(return_value="gathered"))
    monkeypatch.setattr(fp8, "fused_moe_gmm", Mock(return_value="local"))
    layer = make_layer()
    layer.w13_bias = layer.w2_bias = None
    op = scores.prebuild(method(), layer, "silu")
    fp8_method = SimpleNamespace(
        owner=None,
        _tpu_activation_str="silu",
        _use_adaptive_fused_moe=False,
        _moe_lowtok_scores_op=op,
        _gmm_primary_experts=None,
        _tpu_topk_weights_float32=False,
    )
    x = torch.empty(16, 512)
    out = fp8.VllmFp8MoEMethodTPU.apply_monolithic(
        fp8_method, layer, x, torch.empty(16, 512)
    )
    assert out == "gathered"
    scores.apply.assert_not_called()


def test_a_layer_outside_the_backbone_graph_arms_the_scores_entry(enabled, monkeypatch):
    """The row cap runs inside the JAX op per compiled shape, so layers outside
    the "backbone" tag (such as the MTP draft under "eagle_head") also arm the
    scores entry without forking the torch trace."""
    from vllm.compilation import backends

    info = Mock()
    monkeypatch.setattr(scores.logger, "info", info)
    with backends.set_model_tag("eagle_head"):
        assert scores.prebuild(method(), make_layer(), "silu") is enabled
    assert scores.prebuild(method(), make_layer(), "silu") is enabled
    scores.log_summary()
    line = info.call_args.args[0] % info.call_args.args[1:]
    assert line.startswith("moe_lowtok: 2/2 MoE layers armed (scores 2, ids 0)")


def test_summary_counts_entries_and_declines(enabled, monkeypatch):
    info = Mock()
    monkeypatch.setattr(scores.logger, "info", info)
    for _ in range(3):
        scores.prebuild(method(), make_layer(), "silu")
    biased = make_layer()
    biased.e_score_correction_bias = torch.zeros(512)
    scores.prebuild(method(), biased, "silu")
    scores.prebuild(method("v2"), make_layer(), "silu")
    scores.log_summary()
    line = info.call_args.args[0] % info.call_args.args[1:]
    assert line.startswith("moe_lowtok: 4/5 MoE layers armed (scores 3, ids 1)")
    assert "1 x the fused EP kernel owns the layer" in line
    assert "1 x scores declined, ids armed: e_score_correction_bias" in line
    assert scores._LAYERS == []


@pytest.mark.parametrize("num_primary_experts", [None, 4])
@pytest.mark.parametrize("rows, lowtok", [(64, True), (65, False)])
def test_in_op_row_cap_dispatches_lowtok_or_fused_moe_func(
    monkeypatch, rows, lowtok, num_primary_experts
):
    """The row-count fork lives inside the JAX op so torch tracing stays
    uniform; above the cap the grouped fallback gets the op's primary count."""
    monkeypatch.setattr(scores, "moe_lowtok", Mock(return_value="lowtok"))
    monkeypatch.setattr(scores, "fused_moe_func", Mock(return_value="gmm"))
    x = jnp.zeros((rows, 8), dtype=jnp.bfloat16)
    s = jnp.ones((rows, 16), dtype=jnp.float32) / 16.0
    w13 = jnp.zeros((4, 8, 16), dtype=jnp.float8_e4m3fn)
    w2 = jnp.zeros((4, 8, 8), dtype=jnp.float8_e4m3fn)
    s13 = jnp.ones((4, 1, 1, 16), dtype=jnp.float32)
    s2 = jnp.ones((4, 1, 1, 8), dtype=jnp.float32)
    start = jnp.int32(0)
    out = scores._moe_scores_fn(
        x,
        s,
        w13,
        w2,
        s13,
        s2,
        start,
        topk=2,
        num_primary_experts=num_primary_experts,
        **_statics(max_tokens=64),
    )
    assert out == ("lowtok" if lowtok else "gmm")
    if lowtok:
        scores.moe_lowtok.assert_called_once()
        scores.fused_moe_func.assert_not_called()
    else:
        scores.moe_lowtok.assert_not_called()
        scores.fused_moe_func.assert_called_once()
        assert (
            scores.fused_moe_func.call_args.kwargs["num_primary_experts"]
            == num_primary_experts
        )


@pytest.mark.parametrize("has_copies", [False, True])
@pytest.mark.parametrize("float32", [False, True])
def test_the_kernel_gets_the_top_k_weight_dtype_fused_moe_func_uses(
    monkeypatch, float32, has_copies
):
    """Within the cap the kernel rounds its routing weights through bf16 only
    when fused_moe_func would carry bf16 top-k weights: with
    topk_weights_float32 it keeps them in float32."""
    monkeypatch.setattr(scores, "moe_lowtok", Mock(return_value="lowtok"))
    x = jnp.zeros((4, 8), dtype=jnp.bfloat16)
    s = jnp.zeros((4, 512), dtype=jnp.float32)
    w13 = jnp.zeros((68, 8, 16), dtype=jnp.float8_e4m3fn)
    w2 = jnp.zeros((68, 8, 8), dtype=jnp.float8_e4m3fn)
    s13 = jnp.ones((68, 1, 1, 16), dtype=jnp.float32)
    s2 = jnp.ones((68, 1, 1, 8), dtype=jnp.float32)
    tables = (
        (
            jnp.zeros((1024,), dtype=jnp.int32),
            jnp.zeros((512,), dtype=jnp.int32),
            jnp.full((512,), -1, dtype=jnp.int32),
            jnp.zeros((512, 128), dtype=jnp.bfloat16),
        )
        if has_copies
        else ()
    )
    assert (
        scores._moe_scores_fn(
            x,
            s,
            w13,
            w2,
            s13,
            s2,
            jnp.int32(0),
            *tables,
            topk=10,
            has_copies=has_copies,
            **_statics(max_tokens=64, topk_weights_float32=float32),
        )
        == "lowtok"
    )
    dtype = scores.moe_lowtok.call_args.kwargs["topk_weights_dtype"]
    assert jnp.dtype(dtype) == (jnp.float32 if float32 else jnp.bfloat16)


def test_grouped_fallback_leaves_the_weight_dtype_to_fused_moe_func(monkeypatch):
    """Above the cap the routing weights reach fused_moe_func in float32, as
    the softmax computes them, so fused_moe_func's own cast decides their dtype
    (by the topk_weights_float32 it is given, tested in tests/layers/core/
    test_fused_moe_gmm.py), as for the grouped path; a cast to the
    activations' bf16 in the op would discard the option."""
    monkeypatch.setattr(scores, "fused_moe_func", Mock(return_value="gmm"))
    rows = 3
    x = jnp.zeros((rows, 8), dtype=jnp.bfloat16)
    # Logits whose top-2 softmax weights bf16 cannot hold exactly.
    logits = jnp.array(
        [[0.1, 1.3, 0.0, 0.7], [2.0, -1.0, 0.3, 0.2], [0.0, 0.0, 0.5, 0.45]],
        dtype=jnp.float32,
    )
    w13 = jnp.zeros((4, 8, 16), dtype=jnp.float8_e4m3fn)
    w2 = jnp.zeros((4, 8, 8), dtype=jnp.float8_e4m3fn)
    s13 = jnp.ones((4, 1, 1, 16), dtype=jnp.float32)
    s2 = jnp.ones((4, 1, 1, 8), dtype=jnp.float32)
    scores._moe_scores_fn(
        x, logits, w13, w2, s13, s2, jnp.int32(0), topk=2, **_statics()
    )
    weights = scores.fused_moe_func.call_args.args[7]
    top2 = jax.lax.top_k(logits, 2)[0]
    assert weights.dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(weights), jax.nn.softmax(top2, axis=-1))


@pytest.mark.parametrize("float32", [False, True])
def test_the_top_k_weight_dtype_setting_reaches_both_paths(monkeypatch, float32):
    """op_statics reads additional_config["tpu_moe_topk_weights_float32"] when
    the op is built, as the FP8 method does; the grouped fallback passes it to
    fused_moe_func, which casts the routing weights by it."""
    monkeypatch.setattr(
        scores,
        "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(
            additional_config={"tpu_moe_topk_weights_float32": float32}
        ),
    )
    assert scores.op_statics().topk_weights_float32 is float32
    monkeypatch.setattr(scores, "fused_moe_func", Mock(return_value="gmm"))
    x = jnp.zeros((3, 8), dtype=jnp.bfloat16)
    logits = jnp.arange(12, dtype=jnp.float32).reshape(3, 4)
    w13 = jnp.zeros((4, 8, 16), dtype=jnp.float8_e4m3fn)
    w2 = jnp.zeros((4, 8, 8), dtype=jnp.float8_e4m3fn)
    s13 = jnp.ones((4, 1, 1, 16), dtype=jnp.float32)
    s2 = jnp.ones((4, 1, 1, 8), dtype=jnp.float32)
    scores._moe_scores_fn(
        x,
        logits,
        w13,
        w2,
        s13,
        s2,
        jnp.int32(0),
        topk=2,
        **_statics(topk_weights_float32=float32),
    )
    assert scores.fused_moe_func.call_args.kwargs["topk_weights_float32"] is float32


def test_grouped_fallback_runs_the_gmm_schedule_it_is_given(monkeypatch):
    """Above the cap the grouped fallback passes the op's grouped matmul
    schedule to fused_moe_func."""
    monkeypatch.setattr(scores, "fused_moe_func", Mock(return_value="gmm"))
    x = jnp.zeros((3, 8), dtype=jnp.bfloat16)
    logits = jnp.arange(12, dtype=jnp.float32).reshape(3, 4)
    w13 = jnp.zeros((4, 8, 16), dtype=jnp.float8_e4m3fn)
    w2 = jnp.zeros((4, 8, 8), dtype=jnp.float8_e4m3fn)
    s13 = jnp.ones((4, 1, 1, 16), dtype=jnp.float32)
    s2 = jnp.ones((4, 1, 1, 8), dtype=jnp.float32)
    seen = []
    for schedule in ({}, {"gmm_rhs_stream": True}, {"gmm_tuned_fp8_moe": True}):
        scores._moe_scores_fn(
            x, logits, w13, w2, s13, s2, jnp.int32(0), topk=2, **_statics(**schedule)
        )
        kwargs = scores.fused_moe_func.call_args.kwargs
        seen.append((kwargs["gmm_rhs_stream"], kwargs["gmm_tuned_fp8_moe"]))
    assert seen == [(False, False), (True, False), (False, True)]


@pytest.mark.parametrize("router", ["rowmax", "sort"])
def test_grouped_fallback_routes_by_the_option_and_zeroes_padded_rows(
    monkeypatch, router
):
    """Above the cap the fallback takes the top k from the router kernel under
    the router option "rowmax" (TPU_MOE_ROUTER_TOPK's default; the kernel runs
    here in interpret mode) and from jax.lax.top_k under "sort". A padded row,
    all -inf as apply() writes it under TPU_MOE_SKIP_PADDED_TOKENS, comes out
    of the kernel as NaN and out of the sort as -inf, and its softmax is NaN
    either way; it reaches fused_moe_func with zero weights, and the real rows
    with their softmax."""
    monkeypatch.setattr(scores, "fused_moe_func", Mock(return_value="gmm"))
    selected = []

    def router_topk(logits, topk):
        selected.append((logits.shape, str(logits.dtype), topk))
        return router_kernel.select(logits, topk, interpret=True)

    monkeypatch.setattr(scores, "router_topk", router_topk)
    rows, experts, topk, real = 8, 128, 4, [0, 1, 2, 3, 4, 5]
    # Distinct logits in each row, so both selections agree without ties.
    keys = jax.random.split(jax.random.key(0), rows)
    logits = jnp.stack([jax.random.permutation(k, experts) for k in keys]) / 8.0
    logits = logits.at[6:].set(-jnp.inf)  # the two padded rows at the tail
    x = jnp.zeros((rows, 8), dtype=jnp.bfloat16)
    w13 = jnp.zeros((4, 8, 16), dtype=jnp.float8_e4m3fn)
    w2 = jnp.zeros((4, 8, 8), dtype=jnp.float8_e4m3fn)
    s13 = jnp.ones((4, 1, 1, 16), dtype=jnp.float32)
    s2 = jnp.ones((4, 1, 1, 8), dtype=jnp.float32)
    out = scores._moe_scores_fn(
        x,
        logits,
        w13,
        w2,
        s13,
        s2,
        jnp.int32(0),
        topk=topk,
        **_statics(router=router),
    )
    assert out == "gmm"
    rowmax = [((rows, experts), "float32", topk)]
    assert selected == (rowmax if router == "rowmax" else [])
    args = scores.fused_moe_func.call_args.args
    weights, ids = np.asarray(args[7]), np.asarray(args[8])
    top, top_ids = jax.lax.top_k(logits[:6], topk)
    np.testing.assert_array_equal(ids[real], top_ids)
    np.testing.assert_allclose(weights[real], jax.nn.softmax(top, axis=-1), rtol=1e-6)
    assert weights[6:].tolist() == [[0.0] * topk] * 2


@pytest.mark.parametrize("copies", [False, True], ids=["plain", "copies"])
@pytest.mark.parametrize("stream,tuned", [(True, False), (False, True), (True, True)])
def test_the_scores_ops_take_the_gmm_schedule_set_when_built(
    monkeypatch, copies, stream, tuned
):
    """Each scores op gives its grouped fallback the grouped matmul schedule
    set when the op was built, and the op cache is keyed on it: setting the
    schedule after an op exists builds a new op under its own name."""
    built = []

    def jax_op(name, fn):
        op = Mock()
        op.name, op.fn = name, fn
        built.append(op)
        return op

    calls = []
    monkeypatch.setattr(scores, "jax_op", jax_op)
    monkeypatch.setattr(scores, "_OPS", {})
    monkeypatch.setattr(scores, "_moe_scores_fn", lambda *args, **kw: calls.append(kw))
    monkeypatch.setattr(
        fused_moe_gmm, "_GMM_FP8_MOE_SCHEDULE", fused_moe_gmm.GmmFp8MoeSchedule()
    )

    def build():
        if copies:
            return scores._build_copies_op(10, 8, 96)
        return scores._build_op(10, None)

    name = "pallas::moe_lowtok_scores_" + ("copies_k10_r8_o96" if copies else "k10")
    before = build()
    assert build() is before
    fused_moe_gmm.set_gmm_fp8_moe_schedule(rhs_stream=stream, tuned_fp8_moe=tuned)
    after = build()
    assert after is not before and build() is after
    # This jax_op registers nothing, and free_op_name reads the process's
    # torch op registry: each op gets the free form of its name, whatever
    # an earlier test registered.
    assert before.name == scores.free_op_name(name)
    assert after.name == scores.free_op_name(name + f"_gmm{int(stream)}{int(tuned)}")
    operands = range(11 if copies else 7)
    before.fn(*operands)
    after.fn(*operands)
    seen = [(kw["gmm_rhs_stream"], kw["gmm_tuned_fp8_moe"]) for kw in calls]
    assert seen == [(False, False), (stream, tuned)]


def _registration_worker():
    """Builds scores ops through torch_tpu's real jax_op and prints what the
    two tests below check, as one ``RESULT <json>`` line. It runs in a child
    process (registered_in_a_child): torch keeps a custom op for the life of
    the process and free_op_name reads that registry, so ops registered here
    would change the names later tests in the same process get."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    registered = {}
    register = scores.jax_op

    def jax_op(name, fn):
        registered[name] = fn
        return register(name, fn)

    scores.jax_op = jax_op
    result = {}
    op = scores._build_op(10, None)
    layer = make_layer()
    with FakeTensorMode():
        x = torch.empty(4, 512, dtype=torch.bfloat16)
        w = [
            torch.empty(t.shape, dtype=t.dtype)
            for t in (
                layer.w13_weight,
                layer.w2_weight,
                layer.w13_weight_scale_inv,
                layer.w2_weight_scale_inv,
            )
        ]
        out = op(x, torch.empty(4, 512), *w, torch.empty((), dtype=torch.int32))
    result["once"] = {
        "cached": scores._build_op(10, None) is op,
        "names": list(registered),
        "shape": list(out.shape),
        "dtype": str(out.dtype),
    }
    # A cap of 448 and one of 256 make two ops of the same name; at 300 rows
    # an op's program takes the kernel if its own cap is 448.
    os.environ["TPU_MOE_ROUTER_TOPK"] = "sort"
    scores.moe_lowtok = lambda *args, **kwargs: "kernel"
    scores.fused_moe_func = lambda *args, **kwargs: "grouped"
    for copies in (False, True):
        registered.clear()
        base = (
            "pallas::moe_lowtok_scores_copies_k7_r4_o61"
            if copies
            else "pallas::moe_lowtok_scores_k7_p61"
        )
        ops = []
        names = []
        for cap in (448, 256):
            fused_moe_gmm._MOE_LOWTOK_MAX_TOKENS = cap
            names.append(scores.free_op_name(base))
            ops.append(
                scores._build_copies_op(7, 4, 61) if copies else scores._build_op(7, 61)
            )
        operands = (jnp.zeros((300, 8), jnp.bfloat16), jnp.zeros((300, 16)))
        rest = [None] * (9 if copies else 5)
        # Fakes that tell the two registrations apart.
        ops[0].register_fake(lambda x, *_: x.new_empty(1))
        ops[1].register_fake(lambda x, *_: x.new_empty(2))
        with FakeTensorMode():
            args = [torch.empty(4, 8) for _ in range(2 + len(rest))]
            runs = [
                list(ops[0](*args).shape),
                *(
                    list(getattr(torch.ops.pallas, n.split("::")[1])(*args).shape)
                    for n in names
                ),
            ]
        result["copies" if copies else "plain"] = {
            "names": names,
            "registered": list(registered),
            "distinct": ops[1] is not ops[0],
            "next_free": scores.free_op_name(base),
            "paths": [registered[n](*operands, *rest) for n in names],
            "runs": runs,
        }
    print("RESULT " + json.dumps(result))


@pytest.fixture(scope="module")
def registered_in_a_child():
    """What _registration_worker checks, from this file run as a script."""
    proc = subprocess.run(
        [sys.executable, __file__],
        env=dict(os.environ, JAX_PLATFORMS="cpu"),
        capture_output=True,
        text=True,
        timeout=540,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-3000:] + proc.stderr[-3000:]
    return json.loads(lines[-1][len("RESULT ") :])


@pytest.mark.parametrize("copies", [False, True], ids=["plain", "copies"])
def test_ops_built_under_other_statics_register_under_their_own_names(
    registered_in_a_child, copies
):
    """Through torch_tpu's real jax_op, which registers a torch custom op per
    name and lets a second registration under a taken name replace the first
    op's program: a second build under other statics (another cap) registers
    a second op under a new name, so the first keeps its own. The first op's
    program binds its own cap (at 300 rows the first, 448, takes the kernel
    and the second, 256, the grouped path), and the first op and its name run
    the first registration, not the second."""
    base = (
        "pallas::moe_lowtok_scores_copies_k7_r4_o61"
        if copies
        else "pallas::moe_lowtok_scores_k7_p61"
    )
    got = registered_in_a_child["copies" if copies else "plain"]
    assert got["names"] == got["registered"] == [base, base + "_1"]
    assert got["distinct"]
    assert got["next_free"] == base + "_2"
    assert got["paths"] == ["kernel", "grouped"]
    assert got["runs"] == [[1], [1], [2]]


@pytest.mark.parametrize("copies", [False, True], ids=["plain", "copies"])
def test_the_scores_ops_bind_their_statics_when_built(monkeypatch, copies):
    """The armed cap, the router option and fused_moe_func's SparseCore,
    padded-token and one-hot options are read when a scores op is built and
    bound into its body, not read while the body is traced, and the op cache
    is keyed on them: options set after an op exists do not reach its body,
    and the next build makes a new op that takes them."""
    built = []

    def jax_op(name, fn):
        op = Mock()
        op.name, op.fn = name, fn
        built.append(op)
        return op

    calls = []
    monkeypatch.setattr(scores, "jax_op", jax_op)
    monkeypatch.setattr(scores, "_OPS", {})
    monkeypatch.setattr(scores, "_moe_scores_fn", lambda *args, **kw: calls.append(kw))

    def options(cap, router, sparse_core, skip_padded, onehot):
        monkeypatch.setattr(fused_moe_gmm, "_MOE_LOWTOK_MAX_TOKENS", cap)
        monkeypatch.setenv("TPU_MOE_ROUTER_TOPK", router)
        monkeypatch.setenv("USE_MOE_SPARSE_CORE", sparse_core)
        monkeypatch.setenv("TPU_MOE_SKIP_PADDED_TOKENS", skip_padded)
        monkeypatch.setenv("ONEHOT_MOE_PERMUTE_THRESHOLD", onehot)

    def build():
        if copies:
            return scores._build_copies_op(10, 8, 64)
        return scores._build_op(10, None)

    options(448, "rowmax", "1", "0", "7")
    before = build()
    options(0, "sort", "0", "1", "0")
    operands = range(11 if copies else 7)
    before.fn(*operands)
    after = build()
    assert after is not before and build() is after
    after.fn(*operands)
    names = (
        "max_tokens",
        "router",
        "use_sparse_core",
        "skip_padded_tokens",
        "onehot_moe_permute_threshold",
    )
    seen = [tuple(kw[n] for n in names) for kw in calls]
    assert seen == [(448, "rowmax", True, False, 7), (0, "sort", False, True, 0)]


@pytest.mark.parametrize("skip_padded", [False, True])
def test_apply_passes_softmax_scores_and_the_grouped_operand_order(
    monkeypatch, skip_padded
):
    monkeypatch.setenv("TPU_MOE_SKIP_PADDED_TOKENS", "1" if skip_padded else "0")
    padded = torch.tensor([False, True, False])
    monkeypatch.setattr(
        scores.token_padding,
        "padding_mask_for",
        lambda rows, is_local_tensor=False: padded,
    )
    layer = make_layer()
    op = Mock(return_value="out")
    x = torch.randn(3, 512, dtype=torch.bfloat16)
    logits = torch.randn(3, 512, dtype=torch.bfloat16)
    assert scores.apply(op, layer, x, logits) == "out"
    args = op.call_args.args
    want = logits.clone()
    if skip_padded:
        want[1] = float("-inf")
    assert args[0] is x
    torch.testing.assert_close(args[1], want)
    assert args[2:] == (
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale_inv,
        layer.w2_weight_scale_inv,
        layer._experts_start,
    )


@pytest.mark.parametrize("armed", [True, False])
def test_fp8_forward_takes_the_scores_entry_when_armed(monkeypatch, armed):
    monkeypatch.setenv("TPU_MOE_SKIP_PADDED_TOKENS", "0")
    monkeypatch.setattr(fp8, "enable_pipelined_collective_and_compute", lambda: False)
    monkeypatch.setattr(scores, "apply", Mock(return_value="lowtok"))
    monkeypatch.setattr(fp8.moe_routing, "route", Mock(return_value=(None, None)))
    monkeypatch.setattr(fp8, "fused_moe_gmm", Mock(return_value="gmm"))
    method = SimpleNamespace(
        _tpu_activation_str="silu",
        _use_adaptive_fused_moe=False,
        _moe_lowtok_scores_op=Mock() if armed else None,
        _gmm_primary_experts=None,
        _tpu_topk_weights_float32=False,
    )
    layer = make_layer()
    layer.w13_bias = layer.w2_bias = None
    x = torch.empty(129, 512)
    out = fp8.VllmFp8MoEMethodTPU.apply_monolithic(
        method, layer, x, torch.empty(129, 512)
    )
    assert out == ("lowtok" if armed else "gmm")


def test_op_is_built_once_per_topk_and_fakes_the_row_shape(registered_in_a_child):
    """Through the real jax_op: one op per top-k, whose fake keeps the rows."""
    assert registered_in_a_child["once"] == {
        "cached": True,
        "names": ["pallas::moe_lowtok_scores_k10"],
        "shape": [4, 512],
        "dtype": "torch.bfloat16",
    }


def test_copy_enabled_placement_arms_60_backbone_plus_1_mtp_draft_layer(
    enabled, monkeypatch, tmp_path
):
    """With a copy-enabled placement table (e.g. 68 slots = 64 owned + 4 copies),
    the 60 placed backbone layers arm the copy-aware scores op while the unplaced
    61st MTP draft layer (mtp.layers.0.mlp.experts, 64 slots) arms the 0-copy
    scores op, giving 61/61 scores armed."""
    import json

    # Rank r holds its 64 primaries, then copies of rank r + 1's first four.
    table = {
        "experts": 512,
        "shards": 8,
        "copies_per_rank": 4,
        "layers": {
            str(lidx): [
                list(range(r * 64, (r + 1) * 64))
                + [((r + 1) % 8) * 64 + j for j in range(4)]
                for r in range(8)
            ]
            for lidx in range(60)
        },
    }
    pfile = tmp_path / "opt_copies32.json"
    pfile.write_text(json.dumps(table))
    monkeypatch.setenv("TPU_EXPERT_PLACEMENT", str(pfile))
    # A 60-layer target: the drafter's MoE layer is table layer 60, unlisted.
    monkeypatch.setattr(scores.expert_placement, "_target_layers", lambda: 60)

    copies_op = Mock(name="copies_op")
    monkeypatch.setattr(scores, "_build_copies_op", Mock(return_value=copies_op))
    info = Mock()
    monkeypatch.setattr(scores.logger, "info", info)

    for lidx in range(60):
        layer = make_layer(experts=68)
        layer.layer_name = f"language_model.model.layers.{lidx}.mlp.experts"
        layer.moe_config.ep_rank = 3
        assert scores.prebuild(method(), layer, "silu") is copies_op
        assert layer._lowtok_has_copies is True
        # Registered as the layer's non-persistent buffers: they move with
        # the module and stay out of its state dict.
        tables = {"_lowtok_prim", "_lowtok_copy", "_lowtok_hot1h", "_lowtok_tables"}
        assert set(dict(layer.named_buffers())) == tables
        assert not tables & set(layer.state_dict())
        assert layer._lowtok_prim.shape == (512,)
        assert layer._lowtok_copy.shape == (512,)
        assert layer._lowtok_hot1h.shape == (512, 128)
        assert layer._lowtok_tables[0].item() == 3 * 64

    mtp_layer = make_layer(experts=64)
    mtp_layer.layer_name = "mtp.layers.0.mlp.experts"
    assert scores.prebuild(method(), mtp_layer, "silu") is enabled
    assert mtp_layer._lowtok_has_copies is False
    # Its grouped fallback bound: every one of its 64 slots is a primary
    # (expert_placement.primary_experts for an unplaced layer).
    scores._build_op.assert_called_once_with(10, 64)

    scores.log_summary()
    line = info.call_args.args[0] % info.call_args.args[1:]
    assert line.startswith("moe_lowtok: 61/61 MoE layers armed (scores 61, ids 0)")


def test_a_768_expert_copies_layer_gets_tables_of_its_width(
    enabled, monkeypatch, tmp_path
):
    """The copy tables take the layer's global expert count, so a placed
    copies layer of 768 experts (96 primaries and 4 copies per rank at EP8)
    gets the copy-aware op with 768-wide holder and hot tables."""
    import json

    from vllm_torchtpu.kernels.experimental.moe_lowtok import table_offsets

    table = {
        "experts": 768,
        "shards": 8,
        "copies_per_rank": 4,
        "layers": {
            "0": [
                list(range(r * 96, (r + 1) * 96))
                + [((r + 1) % 8) * 96 + j for j in range(4)]
                for r in range(8)
            ]
        },
    }
    pfile = tmp_path / "copies768.json"
    pfile.write_text(json.dumps(table))
    monkeypatch.setenv("TPU_EXPERT_PLACEMENT", str(pfile))
    monkeypatch.setattr(scores.expert_placement, "_target_layers", lambda: 60)
    copies_op = Mock(name="copies_op")
    monkeypatch.setattr(scores, "_build_copies_op", Mock(return_value=copies_op))
    layer = make_layer(experts=100)
    layer.layer_name = "language_model.model.layers.0.mlp.experts"
    layer.global_num_experts = 768
    layer.moe_config.ep_rank = 2
    assert scores.prebuild(method(), layer, "silu") is copies_op
    scores._build_copies_op.assert_called_once_with(10, 8, 96)
    assert layer._lowtok_prim.shape == (768,)
    assert layer._lowtok_copy.shape == (768,)
    assert layer._lowtok_hot1h.shape == (768, 128)
    length = table_offsets(100, 128, num_global_experts=768)[-1]
    assert layer._lowtok_tables.shape == (length,)
    assert layer._lowtok_tables[0].item() == 2 * 96


@pytest.mark.parametrize("copies, served", [(16, True), (17, False)])
def test_copies_past_the_hot_table_keep_the_ids_entry(
    enabled, monkeypatch, tmp_path, copies, served
):
    """The copy-aware kernel holds at most HOT_SLOTS (128) copied experts in
    its hot table. At EP8, 16 copies per rank fill it and the layer takes the
    copy-aware op; 17 (136 copied experts, 81 local slots, inside the
    kernel's 128-slot envelope) would fail building the tables, so the layer
    declines the scores entry and keeps the routed-ids one."""
    import json

    from vllm_torchtpu.kernels.experimental.moe_lowtok import HOT_SLOTS

    assert HOT_SLOTS == 128
    table = {
        "experts": 512,
        "shards": 8,
        "copies_per_rank": copies,
        "layers": {
            "0": [
                list(range(r * 64, (r + 1) * 64))
                + [((r + 1) % 8) * 64 + j for j in range(copies)]
                for r in range(8)
            ]
        },
    }
    pfile = tmp_path / f"copies{copies}.json"
    pfile.write_text(json.dumps(table))
    monkeypatch.setenv("TPU_EXPERT_PLACEMENT", str(pfile))
    monkeypatch.setattr(scores.expert_placement, "_target_layers", lambda: 60)
    copies_op = Mock(name="copies_op")
    monkeypatch.setattr(scores, "_build_copies_op", Mock(return_value=copies_op))
    info = Mock()
    monkeypatch.setattr(scores.logger, "info", info)
    layer = make_layer(experts=64 + copies)
    layer.layer_name = "language_model.model.layers.0.mlp.experts"
    layer.moe_config.ep_rank = 1
    out = scores.prebuild(method(), layer, "silu")
    assert out is (copies_op if served else None)
    assert layer._lowtok_has_copies is served
    scores.log_summary()
    line = info.call_args.args[0] % info.call_args.args[1:]
    entry = "(scores 1, ids 0)" if served else "(scores 0, ids 1)"
    assert line.startswith(f"moe_lowtok: 1/1 MoE layers armed {entry}")


@pytest.mark.parametrize("rows, lowtok", [(64, True), (65, False)])
def test_in_op_row_cap_dispatches_copy_aware_lowtok_or_fused_moe_func(
    monkeypatch, rows, lowtok
):
    monkeypatch.setattr(scores, "moe_lowtok", Mock(return_value="lowtok_copies"))
    monkeypatch.setattr(scores, "fused_moe_func", Mock(return_value="gmm_copies"))
    x = jnp.zeros((rows, 8), dtype=jnp.bfloat16)
    s = jnp.ones((rows, 512), dtype=jnp.float32) / 512.0
    w13 = jnp.zeros((68, 8, 16), dtype=jnp.float8_e4m3fn)
    w2 = jnp.zeros((68, 8, 8), dtype=jnp.float8_e4m3fn)
    s13 = jnp.ones((68, 1, 1, 16), dtype=jnp.float32)
    s2 = jnp.ones((68, 1, 1, 8), dtype=jnp.float32)
    start = jnp.int32(0)
    tables = jnp.zeros((1024,), dtype=jnp.int32)
    prim = jnp.zeros((512,), dtype=jnp.int32)
    copy = jnp.full((512,), -1, dtype=jnp.int32)
    hot1h = jnp.zeros((512, 128), dtype=jnp.bfloat16)
    out = scores._moe_scores_fn(
        x,
        s,
        w13,
        w2,
        s13,
        s2,
        start,
        tables,
        prim,
        copy,
        hot1h,
        topk=10,
        ranks=8,
        owned=64,
        has_copies=True,
        **_statics(max_tokens=64),
    )
    assert out == ("lowtok_copies" if lowtok else "gmm_copies")
    if lowtok:
        scores.moe_lowtok.assert_called_once()
        assert scores.moe_lowtok.call_args.kwargs == {
            "topk": 10,
            "ranks": 8,
            "owned": 64,
            "has_copies": True,
            "from_logits": True,
            "topk_weights_dtype": jnp.bfloat16,
        }
        scores.fused_moe_func.assert_not_called()
    else:
        scores.moe_lowtok.assert_not_called()
        scores.fused_moe_func.assert_called_once()
        assert scores.fused_moe_func.call_args.kwargs["num_primary_experts"] == 64


def test_apply_passes_holder_tables_when_layer_has_copies(monkeypatch):
    monkeypatch.setenv("TPU_MOE_SKIP_PADDED_TOKENS", "0")
    layer = make_layer(experts=68)
    layer._lowtok_has_copies = True
    layer._lowtok_tables = torch.zeros(1024, dtype=torch.int32)
    layer._lowtok_prim = torch.zeros(512, dtype=torch.int32)
    layer._lowtok_copy = torch.full((512,), -1, dtype=torch.int32)
    layer._lowtok_hot1h = torch.zeros((512, 128), dtype=torch.bfloat16)
    op = Mock(return_value="out_copies")
    x = torch.randn(3, 512, dtype=torch.bfloat16)
    logits = torch.randn(3, 512, dtype=torch.bfloat16)
    assert scores.apply(op, layer, x, logits) == "out_copies"
    args = op.call_args.args
    assert args[0] is x
    torch.testing.assert_close(args[1], logits)
    assert args[2:] == (
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale_inv,
        layer.w2_weight_scale_inv,
        layer._experts_start,
        layer._lowtok_tables,
        layer._lowtok_prim,
        layer._lowtok_copy,
        layer._lowtok_hot1h,
    )


if __name__ == "__main__":
    _registration_worker()
