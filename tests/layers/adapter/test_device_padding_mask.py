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
"""Unit tests for opt-in on-device MoE padding mask from query_start_loc."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config import CacheConfig, VllmConfig
from vllm.config.aux_output import AuxOutputConfig

from vllm_torchtpu.additional_config_flags import MOE_DEVICE_PADDING_MASK_KEY
from vllm_torchtpu.layers.adapter import moe_tp_decode, token_padding
from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
    compressed_tensors_moe_w4an_mxfp4 as mxfp4_moe_mod,
)
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.layers.core.sequence_layout import SequenceLayoutKind
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.utils import HASH_IGNORED_ADDITIONAL_CONFIG_KEYS
from vllm_torchtpu.spec_decode.dflash import DFlashProposer


@contextlib.contextmanager
def _forward_attn_metadata(monkeypatch, attn_metadata):
    import vllm.forward_context as fc_mod

    ctx = SimpleNamespace(attn_metadata=attn_metadata)
    monkeypatch.setattr(fc_mod, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(fc_mod, "get_forward_context", lambda: ctx)
    yield


def _attn_meta(
    qsl: list[int],
    layout_kind: str = SequenceLayoutKind.ALL.value,
) -> AttentionMetadata:
    return AttentionMetadata(
        input_positions=None,
        query_start_loc=torch.tensor(qsl, dtype=torch.int32),
        sequence_layout_kind=layout_kind,
    )


def _device_state(
    max_tokens: int,
    *,
    sp_rank: int | None = None,
    tp_size: int = 1,
    retain_calls: list[torch.Tensor] | None = None,
) -> token_padding.TokenPaddingState:
    state = token_padding.TokenPaddingState.create(
        max_tokens,
        torch.device("cpu"),
        sequence_parallel_rank=sp_rank,
        sequence_parallel_size=tp_size,
        retain_host=None if retain_calls is None else retain_calls.append,
        use_device_qsl_mask=True,
    )

    def _fail_copy(*_args, **_kwargs):
        raise AssertionError("unexpected H2D copy on local_padding_mask")

    state.local_padding_mask.copy_ = _fail_copy  # type: ignore[method-assign]
    return state


def test_device_qsl_key_not_hash_ignored() -> None:
    assert MOE_DEVICE_PADDING_MASK_KEY not in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS


def test_device_qsl_update_skips_h2d_and_retain_host() -> None:
    retained: list[torch.Tensor] = []
    state = _device_state(16, retain_calls=retained)
    state.update(3, 16)
    token_padding.set_padding_state(state)
    try:
        token_padding.mark_padding(5, 16)
    finally:
        token_padding.set_padding_state(None)
    assert retained == []


@pytest.mark.parametrize(
    "sp_rank,tp_size,qsl,padded,layout_kind",
    [
        (None, 1, [0, 4, 7, 10, 10], 16, SequenceLayoutKind.ALL.value),
        (0, 4, [0, 3, 6, 6], 16, SequenceLayoutKind.ALL.value),
        (1, 4, [0, 3, 6, 6], 16, SequenceLayoutKind.ALL.value),
        (2, 4, [0, 3, 6, 6], 16, SequenceLayoutKind.ALL.value),
        (3, 4, [0, 3, 6, 6], 16, SequenceLayoutKind.ALL.value),
        # Active step shorter than padded bucket (profiling / real step).
        (None, 1, [0, 1, 2, 3, 4], 16, SequenceLayoutKind.ALL.value),
        # Non-ALL layout leaves weights and router logits untouched.
        (None, 1, [0, 2, 2], 16, SequenceLayoutKind.PARTIAL.value),
    ],
)
def test_device_qsl_padding_mask_sp_and_layout(
    monkeypatch, sp_rank, tp_size, qsl, padded, layout_kind
) -> None:
    is_sp = sp_rank is not None
    state = _device_state(padded, sp_rank=sp_rank, tp_size=tp_size)
    state.update(qsl[-1], padded)
    token_padding.set_padding_state(state)

    # Include a non-AttentionMetadata entry first to verify isinstance filtering.
    meta = {
        "empty_meta": SimpleNamespace(query_start_loc=torch.tensor([99])),
        "layer0": _attn_meta(qsl, layout_kind),
    }

    class _SingleRankGroup:
        world_size = 1

    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_dp_group",
        lambda: _SingleRankGroup(),
    )
    monkeypatch.setattr(
        "vllm_torchtpu.distributed.pcp.get_pcp_group",
        lambda: _SingleRankGroup(),
    )

    try:
        with _forward_attn_metadata(monkeypatch, meta):
            local_rows = padded // tp_size
            ids = torch.zeros((local_rows, 2), dtype=torch.int32)
            weights = torch.full((local_rows, 2), 0.5, dtype=torch.float32)
            logits = torch.ones((local_rows, 3), dtype=torch.float32)

            _, out_weights = token_padding.zero_routing_weights_for_padding(
                ids,
                weights.clone(),
                is_local_tensor=is_sp,
                is_sequence_parallel=is_sp,
            )
            out_logits = token_padding.mask_router_logits_for_padding(
                logits.clone(),
                is_sequence_parallel=is_sp,
            )

            if layout_kind != SequenceLayoutKind.ALL.value:
                assert torch.equal(out_weights, weights)
                assert torch.equal(out_logits, logits)
            else:
                start = (sp_rank or 0) * local_rows
                is_pad = torch.arange(start, start + local_rows) >= qsl[-1]
                expected_weights = torch.where(
                    is_pad[:, None], torch.zeros_like(weights), weights
                )
                assert torch.equal(out_weights, expected_weights)
                assert torch.isnan(out_logits).all(dim=1).tolist() == is_pad.tolist()
    finally:
        token_padding.set_padding_state(None)


def test_device_qsl_dp_gather_non_local(monkeypatch) -> None:
    state = _device_state(4)
    token_padding.set_padding_state(state)

    class _FakeDpGroup:
        world_size = 2

        @staticmethod
        def all_gather(t, dim=0):
            assert t.dtype == torch.int8
            peer = torch.tensor([0, 1, 1, 1], dtype=t.dtype)
            return torch.cat([t, peer], dim=dim)

    class _SinglePcpGroup:
        world_size = 1

    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_dp_group", lambda: _FakeDpGroup()
    )
    monkeypatch.setattr(
        "vllm_torchtpu.distributed.pcp.get_pcp_group", lambda: _SinglePcpGroup()
    )
    try:
        with _forward_attn_metadata(monkeypatch, _attn_meta([0, 2, 2])):
            mask = token_padding.get_padding_mask_for_tokens(8, is_local_tensor=False)
            assert mask is not None
            assert mask.tolist() == [
                False,
                False,
                True,
                True,
                False,
                True,
                True,
                True,
            ]
    finally:
        token_padding.set_padding_state(None)


def test_device_qsl_sequence_parallel_compiles_one_graph(monkeypatch) -> None:
    from vllm_torchtpu.compilation.graph_fingerprint import _graph_fingerprint

    graphs: list[str] = []
    fingerprints: list[str | None] = []

    def backend(gm, example_inputs):
        graphs.append(gm.code)
        fingerprints.append(_graph_fingerprint(gm))
        return gm.forward

    def masked_weights(ids, weights):
        return token_padding.zero_routing_weights_for_padding(
            ids, weights, is_local_tensor=True, is_sequence_parallel=True
        )[1]

    ids = torch.zeros((4, 2), dtype=torch.int32)
    try:
        with _forward_attn_metadata(monkeypatch, _attn_meta([0, 3, 6, 6])):
            for rank, expected_pad in (
                (0, [False, False, False, False]),
                (1, [False, False, True, True]),
            ):
                token_padding.set_padding_state(
                    _device_state(16, sp_rank=rank, tp_size=4)
                )
                torch._dynamo.reset()
                compiled = torch.compile(
                    masked_weights, backend=backend, fullgraph=True
                )
                out = compiled(ids, torch.ones((4, 2)))
                assert (out == 0).all(dim=1).tolist() == expected_pad
    finally:
        token_padding.set_padding_state(None)
        torch._dynamo.reset()

    assert len(graphs) == 2
    assert graphs[0] == graphs[1]
    assert fingerprints[0] is not None
    assert fingerprints[0] == fingerprints[1]


def test_device_qsl_sp_rejects_short_mask_and_missing_rank(monkeypatch) -> None:
    ids = torch.zeros((4, 2), dtype=torch.int32)
    weights = torch.ones((4, 2))
    try:
        with _forward_attn_metadata(monkeypatch, _attn_meta([0, 3, 6])):
            token_padding.set_padding_state(_device_state(12, sp_rank=1, tp_size=4))
            with pytest.raises(ValueError, match="cannot cover"):
                token_padding.zero_routing_weights_for_padding(
                    ids, weights, is_local_tensor=True, is_sequence_parallel=True
                )
            token_padding.set_padding_state(_device_state(16))
            with pytest.raises(ValueError, match="sequence_parallel_rank"):
                token_padding.zero_routing_weights_for_padding(
                    ids, weights, is_local_tensor=True, is_sequence_parallel=True
                )
    finally:
        token_padding.set_padding_state(None)


def test_device_qsl_unavailable_context_never_reads_stale_zeros(monkeypatch) -> None:
    import vllm.forward_context as fc_mod

    state = _device_state(8)
    token_padding.set_padding_state(state)
    try:
        # Missing ForwardContext fails loudly across all masking helpers.
        monkeypatch.setattr(fc_mod, "is_forward_context_available", lambda: False)
        for call in (
            lambda: token_padding.get_padding_mask_for_tokens(4, is_local_tensor=True),
            lambda: token_padding.zero_routing_weights_for_padding(
                torch.zeros((4, 2), dtype=torch.int32),
                torch.ones((4, 2)),
                is_local_tensor=True,
            ),
            lambda: token_padding.mask_router_logits_for_padding(torch.ones((4, 3))),
            lambda: state.get_local_padding_mask(4),
        ):
            with pytest.raises(RuntimeError, match="ForwardContext"):
                call()
        with token_padding.padding_of_rows(lambda m: m[torch.tensor([3, 0])]):
            with pytest.raises(RuntimeError, match="ForwardContext"):
                token_padding.get_padding_mask_for_tokens(2, is_local_tensor=True)
            with pytest.raises(RuntimeError, match="ForwardContext"):
                assert token_padding._padding_state is not None
                token_padding._padding_state.get_local_padding_mask(2)

        # Missing AttentionMetadata in dict also fails loudly.
        with (
            _forward_attn_metadata(monkeypatch, {"other": SimpleNamespace()}),
            pytest.raises(RuntimeError, match="AttentionMetadata"),
        ):
            token_padding.get_padding_mask_for_tokens(4, is_local_tensor=True)

        # Non-ALL layout returns None quietly from masking helpers, while direct
        # local mask access raises NotImplementedError instead of stale zeros.
        with _forward_attn_metadata(
            monkeypatch, _attn_meta([0, 2, 2], SequenceLayoutKind.PARTIAL.value)
        ):
            assert (
                token_padding.get_padding_mask_for_tokens(4, is_local_tensor=True)
                is None
            )
            with pytest.raises(NotImplementedError, match="SequenceLayoutKind.ALL"):
                state.get_local_padding_mask(4)
            with token_padding.padding_of_rows(lambda m: m[torch.tensor([3, 0])]):
                assert (
                    token_padding.get_padding_mask_for_tokens(2, is_local_tensor=True)
                    is None
                )
                with pytest.raises(NotImplementedError, match="SequenceLayoutKind.ALL"):
                    assert token_padding._padding_state is not None
                    token_padding._padding_state.get_local_padding_mask(2)
    finally:
        token_padding.set_padding_state(None)


def test_device_qsl_dummy_run_masks_every_row_without_recompile(monkeypatch) -> None:
    """Non-profiling _dummy_run / idle DP-lockstep passes query_lens=[1]*...
    so qsl[-1] > 0 while update(0, num_tokens) marks 0 valid rows. Every row
    must be masked as padding without triggering recompilation."""
    state = _device_state(16)
    token_padding.set_padding_state(state)
    graphs: list[str] = []

    def backend(gm, example_inputs):
        graphs.append(gm.code)
        return gm.forward

    def masked_weights(ids, weights):
        return token_padding.zero_routing_weights_for_padding(
            ids, weights, is_local_tensor=True
        )[1]

    ids = torch.zeros((8, 2), dtype=torch.int32)
    ones = torch.ones((8, 2))
    try:
        # _dummy_run sets qsl = [0, 1, 2, 3, 4, 4, ...] (qsl[-1] = 4 > 0).
        with _forward_attn_metadata(monkeypatch, _attn_meta([0, 1, 2, 3, 4, 4])):
            torch._dynamo.reset()
            compiled = torch.compile(masked_weights, backend=backend, fullgraph=True)

            # Real step with 4 valid rows -> [4..7] masked.
            state.update(4, 8)
            real_out = compiled(ids, ones)
            assert (real_out == 0).all(dim=1).tolist() == [False] * 4 + [True] * 4

            # Non-profiling dummy / idle DP-lockstep step -> ALL 8 rows masked.
            state.update(0, 8)
            dummy_out = compiled(ids, ones)
            assert (dummy_out == 0).all(dim=1).tolist() == [True] * 8

            # Back to real step -> [4..7] masked again, still 1 compiled graph.
            state.update(4, 8)
            real_out2 = compiled(ids, ones)
            assert (real_out2 == 0).all(dim=1).tolist() == [False] * 4 + [True] * 4
            assert len(graphs) == 1
    finally:
        token_padding.set_padding_state(None)
        torch._dynamo.reset()


def test_qwen4_exp_on_load_preserves_device_qsl_mask(monkeypatch) -> None:
    from tests.models.qwen4_exp.experimental.qwen38_test_utils import set_features
    from vllm_torchtpu.models.qwen4_exp.experimental.runner import steps as q4_steps

    set_features(monkeypatch, VLLM_TPU_TOKEN_PADDING_REUSE=True)
    state = _device_state(16)
    token_padding.set_padding_state(state)
    runner = SimpleNamespace(
        _pp_is_last=True,
        is_pooling_model=True,
        _token_padding_state=state,
        _megakernel=None,
    )
    hooks = q4_steps.RunnerSteps()
    hooks.runner = runner
    hooks._init_runner_steps()
    monkeypatch.setattr(
        "vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.maybe_create",
        lambda _runner: None,
    )
    try:
        hooks.on_load(runner)
        swapped = runner._token_padding_state
        assert isinstance(swapped, q4_steps.SkipUnchangedTokenPaddingState)
        assert swapped.use_device_qsl_mask is True
        assert swapped._all_padded_flag is state._all_padded_flag
        swapped.update(3, 16)
        swapped.update_from_device(3, 16, lambda: torch.zeros(16, dtype=torch.bool))
        swapped.update(0, 16)
        with _forward_attn_metadata(monkeypatch, _attn_meta([0, 3, 3])):
            mask = token_padding.get_padding_mask_for_tokens(8, is_local_tensor=True)
            assert mask is not None
            assert mask.tolist() == [True] * 8
    finally:
        token_padding.set_padding_state(None)


def test_device_qsl_composes_with_padding_of_rows(monkeypatch) -> None:
    state = _device_state(8)
    token_padding.set_padding_state(state)
    outer = torch.tensor([7, 0, 6, 1])
    inner = torch.tensor([1, 2])
    try:
        with (
            _forward_attn_metadata(monkeypatch, _attn_meta([0, 5, 5])),
            token_padding.padding_of_rows(lambda mask: mask[outer]),
        ):
            got_outer = token_padding.get_padding_mask_for_tokens(
                4, is_local_tensor=True
            )
            assert got_outer is not None
            assert got_outer.tolist() == [True, False, True, False]
            with token_padding.padding_of_rows(lambda mask: mask[inner]):
                got_inner = token_padding.get_padding_mask_for_tokens(
                    2, is_local_tensor=True
                )
                assert got_inner is not None
                assert got_inner.tolist() == [False, True]
            with pytest.raises(NotImplementedError, match="Sequence-parallel"):
                token_padding.zero_routing_weights_for_padding(
                    torch.zeros(4, 2, dtype=torch.int32),
                    torch.ones(4, 2),
                    is_local_tensor=True,
                    is_sequence_parallel=True,
                )
    finally:
        token_padding.set_padding_state(None)


def test_moe_tp_decode_uses_device_qsl_mask(monkeypatch) -> None:
    state = _device_state(8)
    token_padding.set_padding_state(state)
    captured: dict[str, torch.Tensor] = {}

    def _fake_op(x, scores, bias, pad_mask, *_rest):
        captured["pad_mask"] = pad_mask
        return x

    layer = SimpleNamespace(
        scoring_func="sigmoid",
        w13_weight=torch.zeros(1),
        w2_weight=torch.zeros(1),
        w13_weight_scale_inv=torch.ones(1),
        w2_weight_scale_inv=torch.ones(1),
        **{name: torch.zeros(1) for name in moe_tp_decode._BUFFERS},
    )
    quant_method = SimpleNamespace(**{moe_tp_decode._OP_ATTR: _fake_op})
    monkeypatch.setattr(
        moe_tp_decode.moe_routing,
        "_apply_scoring_fn",
        lambda _fn, logits: logits,
    )
    try:
        with _forward_attn_metadata(monkeypatch, _attn_meta([0, 3, 3])):
            moe_tp_decode.moe_tp_decode_forward(
                quant_method, layer, torch.zeros(4, 2), torch.zeros(4, 2)
            )
            assert captured["pad_mask"].tolist() == [False, False, False, True]

        with (
            _forward_attn_metadata(
                monkeypatch, _attn_meta([0, 3, 3], SequenceLayoutKind.PARTIAL.value)
            ),
            pytest.raises(NotImplementedError, match="SequenceLayoutKind.ALL"),
        ):
            moe_tp_decode.moe_tp_decode_forward(
                quant_method, layer, torch.zeros(4, 2), torch.zeros(4, 2)
            )
    finally:
        token_padding.set_padding_state(None)


def _runner_for_load_model(monkeypatch, *, additional_config: dict) -> TPUModelRunner:
    from tests.runner.test_model_hooks import patch_load_model_deps

    events: list[str] = []
    patch_load_model_deps(
        monkeypatch, torch.nn.Linear(1, 1), events, skip_padded_tokens=True
    )
    runner = object.__new__(TPUModelRunner)
    runner._token_padding_state = None
    runner._last_sequence_layout_plan = None
    runner._pcp_enabled = False
    runner.pcp_manager = None
    runner.model_config = SimpleNamespace(
        architecture="ToyPaddingForCausalLM", quantization=None
    )
    runner.kv_cache_manager = SimpleNamespace()
    runner.device_config = SimpleNamespace()
    runner.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(use_sequence_parallel_moe=False),
        additional_config=additional_config,
    )
    runner.load_config = None
    runner.mesh = None
    runner.lora_config = None
    runner.drafter = None
    runner.device = torch.device("cpu")
    runner.max_num_tokens = 8
    runner.max_num_reqs = 4
    runner.parallel_config = SimpleNamespace(pipeline_parallel_size=1)
    runner.is_pooling_model = True
    runner._pp_is_last = True
    runner.speculative_config = None
    runner._resolve_bf16_moe_skip_policy = lambda: None
    runner._prompt_logprobs_unsupported_reason = lambda: None
    runner._resolve_static_pooler = lambda: None
    runner._initialize_pallas_kernels = lambda: None
    runner._install_model_all_reduce = lambda: None
    runner._arm_hier_reduce_scatter = lambda: None
    runner._update_num_xla_graphs = lambda case: None
    return runner


def test_runner_load_model_wires_device_qsl_mask(monkeypatch) -> None:
    runner = _runner_for_load_model(
        monkeypatch, additional_config={MOE_DEVICE_PADDING_MASK_KEY: True}
    )
    try:
        TPUModelRunner.load_model(runner)
        assert runner._token_padding_state is not None
        assert runner._token_padding_state.use_device_qsl_mask is True
    finally:
        token_padding.set_padding_state(None)


@pytest.mark.parametrize(
    "case, expected_match",
    [
        ("pcp_static", "SequenceLayoutKind.ALL"),
        ("pcp_manager", "SequenceLayoutKind.ALL"),
        ("mxfp4", "MXFP4"),
        ("dflash", "DFlash"),
    ],
)
def test_runner_load_model_rejects_unsupported_device_qsl_mask(
    monkeypatch, case: str, expected_match: str
) -> None:
    runner = _runner_for_load_model(
        monkeypatch, additional_config={MOE_DEVICE_PADDING_MASK_KEY: True}
    )
    if case == "pcp_static":
        runner._pcp_enabled = True
    elif case == "pcp_manager":
        runner.pcp_manager = object()
    elif case == "mxfp4":
        mxfp4_layer = torch.nn.Linear(1, 1)
        mxfp4_layer.quant_method = object.__new__(
            mxfp4_moe_mod.VllmCompressedTensorsW4ANMxfp4MoEMethod
        )
        monkeypatch.setattr(
            "vllm_torchtpu.runner.tpu_runner.get_model_loader",
            lambda cfg: SimpleNamespace(load_model=lambda **kw: mxfp4_layer),
        )
    elif case == "dflash":
        runner.drafter = object.__new__(DFlashProposer)

    with pytest.raises(NotImplementedError, match=expected_match):
        TPUModelRunner.load_model(runner)


def _platform_vllm_config(
    *, pcp_size: int = 1, spec_method: str | None = None
) -> VllmConfig:
    config = MagicMock(spec=VllmConfig)
    config.additional_config = {MOE_DEVICE_PADDING_MASK_KEY: True}
    config.model_config.is_hybrid = False
    config.cache_config = CacheConfig(enable_prefix_caching=False)
    config.compilation_config.compile_sizes = [16, 32]
    config.scheduler_config.max_num_scheduled_tokens = None
    config.scheduler_config.max_num_batched_tokens = 32
    config.lora_config = None
    config.aux_output_config = AuxOutputConfig()
    config.parallel_config.nnodes = 1
    config.parallel_config.data_parallel_size = 1
    config.parallel_config.pipeline_parallel_size = 1
    config.parallel_config.prefill_context_parallel_size = pcp_size
    config.speculative_config = (
        None if spec_method is None else SimpleNamespace(method=spec_method)
    )
    config.kv_transfer_config = None
    return config


@pytest.mark.parametrize(
    "pcp_size, spec_method, expected",
    [
        (2, None, "SequenceLayoutKind.ALL"),
        (1, "dflash", "dflash"),
        (1, "dspark", "dspark"),
    ],
)
def test_platform_rejects_unsupported_device_qsl_mask(
    pcp_size: int, spec_method: str | None, expected: str
) -> None:
    config = _platform_vllm_config(pcp_size=pcp_size, spec_method=spec_method)
    with (
        patch("vllm_torchtpu.patch_registry.apply"),
        patch(
            "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
        ),
        pytest.raises(NotImplementedError, match=expected),
    ):
        TpuPlatform.check_and_update_config(config)
