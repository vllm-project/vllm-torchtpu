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
"""CPU unit tests and TPU kernel-vs-reference tests for Qwen4Exp MoE."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from jax.sharding import PartitionSpec as P
from tokamax._src.ops.experimental.routing_moe.gmm import plan as gmm_plan_lib
from tokamax._src.ops.experimental.routing_moe.layer import plan as moe_plan_lib
from tokamax._src.ops.experimental.routing_moe.layer.plan import RoutingMoEPlan
from torch import nn
from vllm.model_executor.layers.fused_moe import UnquantizedFusedMoEMethod
from vllm.model_executor.layers.fused_moe.router.zero_expert_router import (
    ZeroExpertRouter,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8MoEMethod
from vllm.model_executor.models.qwen3_next import Qwen3NextSparseMoeBlock

from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a16 import (  # noqa: E501
    VllmCompressedTensorsW4A16MoEMethod,
    _repack_int4_to_fp4_carrier,
)
from vllm_torchtpu.models.qwen4_exp.adapter import moe as moe_adapter
from vllm_torchtpu.models.qwen4_exp.distributed.mesh import build_mesh
from vllm_torchtpu.models.qwen4_exp.layers import moe as moe_layer

if TYPE_CHECKING:
    from collections.abc import Callable


class _StubUnquantMethod(UnquantizedFusedMoEMethod):
    def __init__(self) -> None:
        pass


class _StubFp8Method(Fp8MoEMethod):
    def __init__(self) -> None:
        pass


class _StubUnsupportedMethod:
    pass


class _StubRoutingMoEQuantMethod:
    def __init__(
        self,
        *,
        scale_ndim: int | None = 4,
        weight_quant_dtype: str | None = "int4",
        acc_dtype: str | None = "float32",
    ) -> None:
        self.carrier_enabled = False
        self._scale_ndim = scale_ndim
        self._weight_quant_dtype = weight_quant_dtype
        self._acc_dtype = acc_dtype

    def enable_routing_moe_weight_carrier(self) -> None:
        self.carrier_enabled = True

    @property
    def routing_moe_scale_ndim(self) -> int | None:
        return self._scale_ndim

    @property
    def routing_moe_weight_quant_dtype(self) -> str | None:
        return self._weight_quant_dtype if self.carrier_enabled else None

    @property
    def routing_moe_acc_dtype(self) -> str | None:
        return self._acc_dtype if self.carrier_enabled else None


class _FakeGate(nn.Module):
    def __init__(self, logits: torch.Tensor) -> None:
        super().__init__()
        self._logits = logits

    def forward(self, _x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return self._logits, None


class _FakeSharedExpert(nn.Module):
    def __init__(self, output: torch.Tensor, **kwargs: object) -> None:
        super().__init__()
        self._output = output
        self.kwargs = kwargs

    def forward(self, _x: torch.Tensor) -> torch.Tensor:
        return self._output


def _torch_softmax_topk(
    router_logits: torch.Tensor,
    *,
    k: int,
    renormalize: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain-torch `softmax_topk`, so stubbed blocks route without the jax_op."""
    scores = router_logits.float().softmax(dim=-1)
    weights, ids = torch.topk(scores, k=k, dim=-1)
    if renormalize:
        weights = weights / torch.clamp(weights.sum(dim=-1, keepdim=True), min=1e-20)
    return weights, ids.to(torch.int32)


def _make_stub_block(
    monkeypatch: pytest.MonkeyPatch,
    *,
    hidden_size: int = 16,
    hidden_dim: int | None = None,
    num_experts: int = 8,
    topk: int = 2,
    tp_size: int = 1,
    ep_size: int = 1,
    ep_rank: int = 0,
    dp_size: int = 1,
    pcp_size: int = 1,
    use_ep: bool = False,
    has_bias: bool = False,
    quant_method: object | None = None,
    sequence_parallel: bool = False,
    is_sequence_parallel: bool = False,
    replicate_shared_expert: bool = False,
    shared_expert: nn.Module | None = None,
    has_shared_expert: bool = True,
    do_naive_dispatch_combine: bool = False,
    skip_final_all_reduce: bool = False,
    scoring_func: str = "softmax",
    e_score_correction_bias: torch.Tensor | None = None,
    routed_scaling_factor: float = 1.0,
    custom_routing_function: object | None = None,
    expert_placement_strategy: str = "linear",
    router: object | None = None,
    routed_input_transform: object | None = None,
    routed_output_transform: object | None = None,
    renormalize: bool = True,
    capture_fn: Callable[[torch.Tensor], None] | None = None,
    expert_map: torch.Tensor | None = None,
    mesh_size: int | None = None,
    tp_rank: int = 0,
    moe_fn: Callable[..., torch.Tensor] | None = None,
    moe_output_complete: bool = True,
    gate_logits: torch.Tensor | None = None,
    additional_config: dict[str, object] | None = None,
) -> tuple[moe_layer.Qwen4ExpSparseMoeBlock, list[dict[str, object]]]:
    """Constructs Qwen4ExpSparseMoeBlock with stubbed parent init and bridge."""
    resolved_quant = _StubUnquantMethod() if quant_method is None else quant_method
    resolved_shared = (
        None
        if not has_shared_expert
        else (
            shared_expert
            if shared_expert is not None
            else _FakeSharedExpert(torch.ones(3, hidden_size))
        )
    )
    resolved_logits = (
        gate_logits if gate_logits is not None else torch.randn(3, num_experts)
    )

    def _fake_parent_init(
        self: moe_layer.Qwen4ExpSparseMoeBlock,
        _vllm_config: object,
        prefix: str = "",
    ) -> None:
        del prefix
        nn.Module.__init__(self)
        self.tp_size = tp_size
        self.ep_size = ep_size
        self.is_sequence_parallel = is_sequence_parallel
        self.replicate_shared_expert = replicate_shared_expert
        self.shared_expert_gate = nn.Linear(hidden_size, 1, bias=False)
        self.shared_expert = resolved_shared
        self.gate = _FakeGate(resolved_logits)
        moe_cfg = SimpleNamespace(
            hidden_dim=hidden_size if hidden_dim is None else hidden_dim,
            dp_size=dp_size,
            pcp_size=pcp_size,
            tp_size=tp_size,
            ep_size=ep_size,
            ep_rank=ep_rank,
            use_ep=use_ep,
            has_bias=has_bias,
            skip_final_all_reduce=skip_final_all_reduce,
            experts_per_token=topk,
        )
        local_experts = num_experts // ep_size if use_ep else num_experts
        routed = SimpleNamespace(
            quant_method=resolved_quant,
            global_num_experts=num_experts,
            expert_map=expert_map,
            scoring_func=scoring_func,
            e_score_correction_bias=e_score_correction_bias,
            routed_scaling_factor=routed_scaling_factor,
            custom_routing_function=custom_routing_function,
            expert_placement_strategy=expert_placement_strategy,
            renormalize=renormalize,
            capture_fn=capture_fn,
            moe_config=moe_cfg,
            w13_weight=torch.zeros(local_experts, hidden_size, 32),
            w2_weight=torch.zeros(local_experts, 16, hidden_size),
            w13_weight_scale_inv=torch.ones(local_experts, 1, 1, 32),
            w2_weight_scale_inv=torch.ones(local_experts, 1, 1, hidden_size),
        )
        self.experts = SimpleNamespace(
            routed_experts=routed,
            moe_config=moe_cfg,
            router=router if router is not None else object(),
            routed_input_transform=routed_input_transform,
            routed_output_transform=routed_output_transform,
            do_naive_dispatch_combine=do_naive_dispatch_combine,
            _shared_experts=resolved_shared,
        )

    monkeypatch.setattr(Qwen3NextSparseMoeBlock, "__init__", _fake_parent_init)
    monkeypatch.setattr(
        moe_layer,
        "Qwen3NextMLP",
        lambda **kwargs: _FakeSharedExpert(torch.ones(3, hidden_size), **kwargs),
    )

    build_calls: list[dict[str, object]] = []
    expected_mesh_size = (
        mesh_size if mesh_size is not None else (ep_size if use_ep else tp_size)
    )

    def _fake_build_mesh(axis_name: str) -> SimpleNamespace:
        return SimpleNamespace(axis_names=(axis_name,), size=expected_mesh_size)

    def _fake_build_moe(**kwargs: object) -> tuple[Callable[..., torch.Tensor], bool]:
        build_calls.append(kwargs)
        fn = (
            moe_fn
            if moe_fn is not None
            else (lambda *, hidden_states, **_kw: torch.zeros_like(hidden_states))
        )
        return fn, moe_output_complete

    monkeypatch.setattr(moe_layer, "build_mesh", _fake_build_mesh)
    monkeypatch.setattr(moe_layer, "build_moe", _fake_build_moe)
    monkeypatch.setattr(moe_layer, "softmax_topk", _torch_softmax_topk)
    monkeypatch.setattr(
        moe_layer, "tp_rank_buffer", lambda: torch.tensor([tp_rank], dtype=torch.int32)
    )

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                hidden_size=hidden_size,
                shared_expert_intermediate_size=16,
                hidden_act="silu",
            )
        ),
        quant_config=None,
        additional_config={} if additional_config is None else additional_config,
    )
    block = moe_layer.Qwen4ExpSparseMoeBlock(
        vllm_config,
        prefix="model.layers.0.mlp",
        sequence_parallel=sequence_parallel,
    )
    return block, build_calls


# ---------------------------------------------------------------------------
# CPU unit tests
# ---------------------------------------------------------------------------
@pytest.mark.usefixtures("cpu_model_tests")
@pytest.mark.parametrize(
    ("ep_axis", "tp_axis", "scale_ndim", "sequence_parallel", "want"),
    [
        pytest.param(
            "x",
            None,
            4,
            True,
            (P("x"), P("x", None, None, None), P("x", None, None, None)),
            id="ep_subchannel_sp",
        ),
        pytest.param(
            None,
            "x",
            4,
            False,
            (P(None), P(None, None, None, "x"), P(None, "x", None, None)),
            id="tp_subchannel",
        ),
        pytest.param(
            "x",
            None,
            3,
            False,
            (P(None), P("x", None, None), P("x", None, None)),
            id="ep_block_scaled",
        ),
        pytest.param(
            None,
            "x",
            3,
            True,
            (P("x"), P(None, None, "x"), P(None, "x", None)),
            id="tp_block_scaled_sp",
        ),
        pytest.param(
            "x",
            None,
            None,
            False,
            (P(None), P("x", None, None, None), P("x", None, None, None)),
            id="ep_bf16",
        ),
    ],
)
def test_representative_spec_partition_specs(
    ep_axis: str | None,
    tp_axis: str | None,
    scale_ndim: int | None,
    sequence_parallel: bool,
    want: tuple[P, P, P],
) -> None:
    spec = moe_adapter._representative_spec(
        mesh=jax.sharding.AbstractMesh((2,), ("x",)),
        ep_axis=ep_axis,
        tp_axis=tp_axis,
        activation="silu",
        sequence_parallel=sequence_parallel,
        scale_ndim=scale_ndim,
        reduce_output=True,
    )
    assert (spec.act_pspec, spec.w1_scale_pspec, spec.w2_scale_pspec) == want


@pytest.mark.usefixtures("cpu_model_tests")
def test_representative_spec_rejects_scale_ndim() -> None:
    with pytest.raises(ValueError, match="Unsupported scale_ndim=2"):
        moe_adapter._representative_spec(
            mesh=jax.sharding.AbstractMesh((2,), ("x",)),
            ep_axis="x",
            tp_axis=None,
            activation="silu",
            sequence_parallel=False,
            scale_ndim=2,
            reduce_output=True,
        )


@pytest.mark.usefixtures("cpu_model_tests")
@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"quant_method": _StubUnsupportedMethod()}, "_StubUnsupportedMethod"),
        ({"dp_size": 2}, "data parallelism"),
        ({"pcp_size": 2}, "prefill context parallel"),
        ({"has_bias": True}, "expert bias"),
        ({"is_sequence_parallel": True}, "upstream's sequence parallel"),
        ({"replicate_shared_expert": True}, "misaligned shared expert"),
        ({"has_shared_expert": False}, "no shared expert"),
        ({"do_naive_dispatch_combine": True}, "dispatch of tokens"),
        ({"hidden_dim": 32}, "need padding"),
        ({"scoring_func": "sigmoid"}, "softmax"),
        ({"e_score_correction_bias": torch.zeros(8)}, "score correction bias"),
        ({"routed_scaling_factor": 2.0}, "routed scaling factor"),
        ({"custom_routing_function": object()}, "custom routing function"),
        (
            {"use_ep": True, "ep_size": 2, "expert_placement_strategy": "round_robin"},
            "linear",
        ),
        ({"use_ep": True, "ep_size": 3, "num_experts": 8}, "do not divide evenly"),
        ({"use_ep": True, "ep_size": 2, "mesh_size": 4}, "ranks in a job of 4"),
        ({"router": object.__new__(ZeroExpertRouter)}, "zero-expert router"),
    ],
    ids=[
        "quant_method",
        "dp",
        "pcp",
        "bias",
        "upstream_sp",
        "misaligned_shared",
        "no_shared",
        "naive_dispatch",
        "hidden_pad",
        "scoring_func",
        "score_bias",
        "scaling_factor",
        "custom_routing",
        "non_linear_ep",
        "non_divisible_experts",
        "mesh_mismatch",
        "zero_expert_router",
    ],
)
def test_moe_block_rejects_unsupported_configs_in_init(
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(NotImplementedError, match=match):
        _make_stub_block(monkeypatch, **overrides)


@pytest.mark.usefixtures("cpu_model_tests")
def test_moe_block_rejects_routing_simulation_in_init(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        moe_layer.vllm_envs, "VLLM_MOE_ROUTING_SIMULATION_STRATEGY", "uniform_random"
    )
    with pytest.raises(NotImplementedError, match="routing simulation"):
        _make_stub_block(monkeypatch)


@pytest.mark.usefixtures("cpu_model_tests")
def test_moe_block_rejects_already_sequence_parallel_in_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    block, _ = _make_stub_block(monkeypatch)
    with pytest.raises(NotImplementedError, match="already_sequence_parallel"):
        block(torch.zeros(3, 16), already_sequence_parallel=True)


@pytest.mark.usefixtures("cpu_model_tests")
@pytest.mark.parametrize(
    (
        "kwargs",
        "expected_axis",
        "expected_ep",
        "expected_tp",
        "expected_scale_ndim",
        "expected_ep_rank",
    ),
    [
        (
            {"tp_size": 1, "ep_size": 1, "use_ep": False},
            "ep",
            None,
            None,
            None,
            None,
        ),
        (
            {
                "tp_size": 1,
                "ep_size": 1,
                "use_ep": False,
                "expert_map": None,
                "quant_method": _StubFp8Method(),
            },
            "ep",
            None,
            None,
            4,
            None,
        ),
        (
            {
                "tp_size": 4,
                "ep_size": 1,
                "use_ep": False,
                "quant_method": _StubFp8Method(),
            },
            "tp",
            None,
            "tp",
            4,
            None,
        ),
        (
            {
                "tp_size": 1,
                "ep_size": 4,
                "ep_rank": 2,
                "use_ep": True,
                # Permuted expert_map (as written by TPU_EXPERT_PLACEMENT): slot 0
                # holds checkpoint expert 7, while runtime ep_shard_idx is ep_rank=2.
                "expert_map": torch.tensor([-1, 1, -1, -1, -1, -1, -1, 0]),
                "quant_method": _StubFp8Method(),
            },
            "ep",
            "ep",
            None,
            4,
            2,
        ),
    ],
    ids=["single_chip_bf16", "ep1_none_map_fp8", "pure_tp_fp8", "ep4_placed_fp8"],
)
def test_moe_block_resolves_parallelism_and_quant_modes(
    monkeypatch: pytest.MonkeyPatch,
    kwargs: dict[str, object],
    expected_axis: str,
    expected_ep: str | None,
    expected_tp: str | None,
    expected_scale_ndim: int | None,
    expected_ep_rank: int | None,
) -> None:
    block, build_calls = _make_stub_block(monkeypatch, **kwargs)
    assert len(build_calls) == 1
    call = build_calls[0]
    assert call["mesh"].axis_names == (expected_axis,)
    assert call["ep_axis"] == expected_ep
    assert call["tp_axis"] == expected_tp
    assert call["scale_ndim"] == expected_scale_ndim
    if expected_ep_rank is None:
        assert block.ep_shard_idx is None
    else:
        assert block.ep_shard_idx is not None
        assert block.ep_shard_idx.dtype == torch.int32
        assert block.ep_shard_idx.tolist() == [expected_ep_rank]


@pytest.mark.usefixtures("cpu_model_tests")
@pytest.mark.parametrize("renormalize", [True, False], ids=["renorm", "raw"])
@pytest.mark.parametrize("fp8", [False, True], ids=["unquant", "fp8"])
def test_moe_block_router_capture_and_scale_forwarding(
    monkeypatch: pytest.MonkeyPatch,
    renormalize: bool,
    fp8: bool,
) -> None:
    torch.manual_seed(0)
    logits = torch.randn(3, 8)
    captured_ids: list[torch.Tensor] = []
    seen_moe_kwargs: list[dict[str, object]] = []

    def _record_moe(**kwargs: object) -> torch.Tensor:
        seen_moe_kwargs.append(kwargs)
        hidden = kwargs["hidden_states"]
        assert isinstance(hidden, torch.Tensor)
        return torch.zeros_like(hidden)

    block, _ = _make_stub_block(
        monkeypatch,
        quant_method=_StubFp8Method() if fp8 else _StubUnquantMethod(),
        renormalize=renormalize,
        capture_fn=captured_ids.append,
        gate_logits=logits,
        moe_fn=_record_moe,
    )
    x = torch.randn(3, 16, dtype=torch.bfloat16)
    block(x)

    assert len(seen_moe_kwargs) == 1
    kw = seen_moe_kwargs[0]
    expected_w, expected_ids = _torch_softmax_topk(logits, k=2, renormalize=renormalize)
    assert kw["topk_weights"].dtype == torch.bfloat16
    torch.testing.assert_close(
        kw["topk_weights"], expected_w.to(torch.bfloat16), rtol=0, atol=0
    )
    torch.testing.assert_close(kw["topk_ids"], expected_ids, rtol=0, atol=0)
    assert len(captured_ids) == 1
    torch.testing.assert_close(captured_ids[0], expected_ids, rtol=0, atol=0)
    if fp8:
        assert kw["w1_scale"] is block.experts.routed_experts.w13_weight_scale_inv
        assert kw["w2_scale"] is block.experts.routed_experts.w2_weight_scale_inv
    else:
        assert kw["w1_scale"] is None
        assert kw["w2_scale"] is None


@pytest.mark.usefixtures("cpu_model_tests")
@pytest.mark.parametrize(
    ("sequence_parallel", "tp_rank", "num_valid", "want_kept"),
    [
        pytest.param(False, 0, 2, [True, True, False], id="replicated"),
        pytest.param(False, 0, 3, [True, True, True], id="no_padding"),
        # Rank 1's shard holds step rows 3 to 5; rows 4 and 5 are padding.
        pytest.param(True, 1, 4, [True, False, False], id="sp_rank1"),
        pytest.param(True, 0, 4, [True, True, True], id="sp_rank0"),
    ],
)
def test_moe_block_zeroes_padded_routing_weights(
    monkeypatch: pytest.MonkeyPatch,
    sequence_parallel: bool,
    tp_rank: int,
    num_valid: int,
    want_kept: list[bool],
) -> None:
    """Padded rows reach the routing MoE op with zero weights and their ids."""
    torch.manual_seed(0)
    logits = torch.randn(3, 8)
    seen: list[dict[str, object]] = []

    def _record_moe(**kwargs: object) -> torch.Tensor:
        seen.append(kwargs)
        hidden = kwargs["hidden_states"]
        assert isinstance(hidden, torch.Tensor)
        return torch.zeros_like(hidden)

    block, _ = _make_stub_block(
        monkeypatch,
        tp_size=2 if sequence_parallel else 1,
        sequence_parallel=sequence_parallel,
        tp_rank=tp_rank,
        gate_logits=logits,
        moe_fn=_record_moe,
    )
    block(
        torch.randn(3, 16, dtype=torch.bfloat16),
        num_valid_tokens=torch.tensor([num_valid], dtype=torch.int32),
    )

    (kw,) = seen
    want_w, want_ids = _torch_softmax_topk(logits, k=2, renormalize=True)
    want_w = torch.where(
        torch.tensor(want_kept)[:, None], want_w, torch.zeros_like(want_w)
    )
    torch.testing.assert_close(
        kw["topk_weights"], want_w.to(torch.bfloat16), rtol=0, atol=0
    )
    torch.testing.assert_close(kw["topk_ids"], want_ids, rtol=0, atol=0)


@pytest.mark.usefixtures("cpu_model_tests")
@pytest.mark.parametrize(
    ("tp_size", "sequence_parallel", "moe_complete", "expected_ar_inputs"),
    [
        (4, False, False, 1),
        (4, False, True, 1),
        (4, True, True, 0),
        (1, False, True, 0),
    ],
    ids=["partial_moe", "complete_moe_tp", "sp_replicated_shared", "tp1"],
)
def test_moe_block_output_reduction_branches(
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    sequence_parallel: bool,
    moe_complete: bool,
    expected_ar_inputs: int,
) -> None:
    ar_calls: list[torch.Tensor] = []

    def _fake_all_reduce(t: torch.Tensor) -> torch.Tensor:
        ar_calls.append(t.clone())
        return t * 10.0

    monkeypatch.setattr(moe_layer, "tensor_model_parallel_all_reduce", _fake_all_reduce)
    routed_val = torch.full((3, 16), 2.0)
    shared_val = torch.full((3, 16), 3.0)
    block, _ = _make_stub_block(
        monkeypatch,
        tp_size=tp_size,
        sequence_parallel=sequence_parallel,
        moe_output_complete=moe_complete,
        shared_expert=_FakeSharedExpert(shared_val),
        moe_fn=lambda *, hidden_states, **_kw: routed_val.to(hidden_states.dtype),
    )
    out = block(torch.zeros(3, 16))
    assert len(ar_calls) == expected_ar_inputs
    if sequence_parallel:
        assert block.shared_expert.kwargs["disable_tp"] is True
        assert block.experts._shared_experts is None
        torch.testing.assert_close(out, routed_val + torch.ones(3, 16), rtol=0, atol=0)
    elif not moe_complete:
        torch.testing.assert_close(ar_calls[0], routed_val + shared_val, rtol=0, atol=0)
        torch.testing.assert_close(out, (routed_val + shared_val) * 10.0)
    elif tp_size > 1:
        torch.testing.assert_close(ar_calls[0], shared_val, rtol=0, atol=0)
        torch.testing.assert_close(out, routed_val + shared_val * 10.0)
    else:
        torch.testing.assert_close(out, routed_val + shared_val, rtol=0, atol=0)


@pytest.mark.usefixtures("cpu_model_tests")
@pytest.mark.parametrize(
    (
        "additional_config",
        "tp_size",
        "ep_size",
        "use_ep",
        "sequence_parallel",
        "expected_remote_scatter",
    ),
    [
        ({}, 1, 2, True, True, False),
        ({"tpu_moe_remote_scatter": False}, 1, 2, True, True, False),
        ({"tpu_moe_remote_scatter": False}, 4, 1, False, False, False),
        ({"tpu_moe_remote_scatter": True}, 1, 2, True, True, True),
    ],
    ids=["unset", "false_ep_sp", "false_tp", "true_ep_sp"],
)
def test_moe_block_forwards_remote_scatter_flag(
    monkeypatch: pytest.MonkeyPatch,
    additional_config: dict[str, object],
    tp_size: int,
    ep_size: int,
    use_ep: bool,
    sequence_parallel: bool,
    expected_remote_scatter: bool,
) -> None:
    _, build_calls = _make_stub_block(
        monkeypatch,
        tp_size=tp_size,
        ep_size=ep_size,
        use_ep=use_ep,
        sequence_parallel=sequence_parallel,
        additional_config=additional_config,
    )
    assert len(build_calls) == 1
    assert build_calls[0]["remote_scatter"] is expected_remote_scatter


@pytest.mark.usefixtures("cpu_model_tests")
@pytest.mark.parametrize(
    ("tp_size", "ep_size", "use_ep", "sequence_parallel"),
    [
        (1, 2, True, False),
        (4, 1, False, True),
        (1, 1, False, False),
    ],
    ids=["ep_no_sp", "pure_tp", "single_chip"],
)
def test_moe_block_rejects_remote_scatter_without_pure_ep_sp(
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    ep_size: int,
    use_ep: bool,
    sequence_parallel: bool,
) -> None:
    with pytest.raises(NotImplementedError, match="tpu_moe_remote_scatter"):
        _make_stub_block(
            monkeypatch,
            tp_size=tp_size,
            ep_size=ep_size,
            use_ep=use_ep,
            sequence_parallel=sequence_parallel,
            additional_config={"tpu_moe_remote_scatter": True},
        )


def _build_ep_silu_moe(
    *, sequence_parallel: bool, **extra: object
) -> tuple[Callable[..., torch.Tensor], bool]:
    """Builds a single-device EP routing MoE; `extra` is passed to `build_moe`."""
    mesh = jax.sharding.Mesh(np.array([jax.devices()[0]]), ("ep",))
    return moe_adapter.build_moe(
        mesh=mesh,
        ep_axis="ep",
        tp_axis=None,
        activation="silu",
        sequence_parallel=sequence_parallel,
        scale_ndim=None,
        **extra,
    )


@pytest.mark.usefixtures("cpu_model_tests")
def test_build_moe_remote_scatter_plan() -> None:
    fn_default, reduce_default = _build_ep_silu_moe(sequence_parallel=False)
    fn_false, reduce_false = _build_ep_silu_moe(
        sequence_parallel=False, remote_scatter=False
    )
    fn_sp_default, _ = _build_ep_silu_moe(sequence_parallel=True)
    fn_true, reduce_true = _build_ep_silu_moe(
        sequence_parallel=True, remote_scatter=True
    )
    fn_true_plan, _ = _build_ep_silu_moe(
        sequence_parallel=True, moe_plan=RoutingMoEPlan(remote_scatter=True)
    )
    assert reduce_default is False
    assert reduce_false is False
    assert reduce_true is True
    assert fn_false is fn_default
    assert fn_true is fn_true_plan
    assert fn_true is not fn_sp_default


@pytest.mark.usefixtures("cpu_model_tests")
def test_build_moe_rejects_plan_and_remote_scatter() -> None:
    with pytest.raises(ValueError, match="Pass moe_plan or remote_scatter"):
        _build_ep_silu_moe(
            sequence_parallel=True, moe_plan=RoutingMoEPlan(), remote_scatter=True
        )


@pytest.mark.usefixtures("cpu_model_tests")
def test_moe_block_wires_routing_moe_quant_method(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qm = _StubRoutingMoEQuantMethod(
        scale_ndim=4, weight_quant_dtype="int4", acc_dtype="float32"
    )
    assert isinstance(qm, moe_layer.RoutingMoEQuantMethod)
    _, build_calls = _make_stub_block(monkeypatch, quant_method=qm)
    assert qm.carrier_enabled is True
    assert len(build_calls) == 1
    assert build_calls[0]["scale_ndim"] == 4
    assert build_calls[0]["weight_quant_dtype"] == "int4"
    assert build_calls[0]["acc_dtype"] == "float32"


@pytest.mark.usefixtures("cpu_model_tests")
def test_compressed_tensors_w4_method_is_a_routing_moe_quant_method() -> None:
    method = VllmCompressedTensorsW4A16MoEMethod(
        SimpleNamespace(
            num_bits=4, strategy="group", symmetric=True, actorder=None, group_size=128
        ),
        None,
        SimpleNamespace(),
    )
    assert isinstance(method, moe_layer.RoutingMoEQuantMethod)


@pytest.mark.usefixtures("cpu_model_tests")
def test_merge_acc_dtype_preserves_existing_plan_fields() -> None:
    f32 = jnp.dtype(jnp.float32)
    bf16 = jnp.dtype(jnp.bfloat16)

    assert moe_adapter._merge_acc_dtype(None, None) is None
    assert moe_adapter._merge_acc_dtype(None, f32) == moe_plan_lib.RoutingMoEPlan(
        gmm_plan=gmm_plan_lib.RoutingGmmPlan(acc_dtype=f32)
    )

    existing = moe_plan_lib.RoutingMoEPlan(
        remote_scatter=True,
        gmm_plan=gmm_plan_lib.RoutingGmmPlan(tile_m=128),
    )
    merged = moe_adapter._merge_acc_dtype(existing, f32)
    assert merged == moe_plan_lib.RoutingMoEPlan(
        remote_scatter=True,
        gmm_plan=gmm_plan_lib.RoutingGmmPlan(tile_m=128, acc_dtype=f32),
    )

    explicit = moe_plan_lib.RoutingMoEPlan(
        gmm_plan=gmm_plan_lib.RoutingGmmPlan(tile_m=128, acc_dtype=bf16)
    )
    assert moe_adapter._merge_acc_dtype(explicit, f32) == explicit

    scatter_only = moe_plan_lib.RoutingMoEPlan(remote_scatter=True)
    assert moe_adapter._merge_acc_dtype(
        scatter_only, f32
    ) == moe_plan_lib.RoutingMoEPlan(
        remote_scatter=True,
        gmm_plan=gmm_plan_lib.RoutingGmmPlan(acc_dtype=f32),
    )


@pytest.mark.usefixtures("cpu_model_tests")
def test_bitcast_weight_same_bitwidth_and_mismatch() -> None:
    raw = jnp.array([0, 1, -1, -8, 7], dtype=jnp.int4)
    carrier = jax.lax.bitcast_convert_type(raw, jnp.float4_e2m1fn)
    recovered = moe_adapter._bitcast_weight(carrier, jnp.dtype(jnp.int4))
    assert recovered.dtype == jnp.dtype(jnp.int4)
    np.testing.assert_array_equal(np.asarray(recovered), np.asarray(raw))

    w_u8 = jnp.zeros((2, 4), dtype=jnp.int8)
    cast_fp8 = moe_adapter._bitcast_weight(w_u8, jnp.dtype(jnp.float8_e4m3fn))
    assert cast_fp8.dtype == jnp.dtype(jnp.float8_e4m3fn)

    with pytest.raises(ValueError, match="same bitwidth"):
        moe_adapter._bitcast_weight(w_u8, jnp.dtype(jnp.int4))


@pytest.mark.usefixtures("cpu_model_tests")
def test_build_moe_wires_effective_plan_bitcast_and_distinct_op_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registered: list[tuple[str, Callable[..., jnp.ndarray]]] = []
    modular_calls: list[dict[str, object]] = []

    def _fake_spec(**kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            activation=kwargs["activation"],
            tp_axis=kwargs["tp_axis"],
            ep_axis=kwargs["ep_axis"],
            use_sp=kwargs["sequence_parallel"],
            reduce_output=kwargs["reduce_output"],
            act_pspec=None,
            w1_pspec=None,
            w2_pspec=None,
            w1_scale_pspec=None,
            w2_scale_pspec=None,
            ep_shard_idx_pspec=None,
            out_pspec=None,
        )

    def _fake_jax_op(
        name: str,
        fn: Callable[..., jnp.ndarray],
        **_kwargs: object,
    ) -> SimpleNamespace:
        registered.append((name, fn))
        return SimpleNamespace(register_fake=lambda _f: None)

    def _fake_modular(**kwargs: object) -> jnp.ndarray:
        modular_calls.append(kwargs)
        hidden = kwargs["hidden_states"]
        assert isinstance(hidden, jnp.ndarray)
        return hidden

    monkeypatch.setattr(moe_adapter, "_representative_spec", _fake_spec)
    monkeypatch.setattr(moe_adapter.pallas, "jax_op", _fake_jax_op)
    monkeypatch.setattr(moe_adapter.modular, "routing_moe", _fake_modular)

    mesh = jax.sharding.AbstractMesh((2,), ("ep",))
    moe_adapter._build_moe_cached.cache_clear()
    try:
        moe_adapter.build_moe(
            mesh=mesh,
            ep_axis="ep",
            tp_axis=None,
            activation="silu",
            sequence_parallel=False,
            scale_ndim=4,
            moe_plan=None,
        )
        moe_adapter.build_moe(
            mesh=mesh,
            ep_axis="ep",
            tp_axis=None,
            activation="silu",
            sequence_parallel=False,
            scale_ndim=4,
            moe_plan=None,
            weight_quant_dtype="int4",
            acc_dtype="float32",
        )
        moe_adapter.build_moe(
            mesh=mesh,
            ep_axis="ep",
            tp_axis=None,
            activation="silu",
            sequence_parallel=False,
            scale_ndim=4,
            moe_plan=None,
            weight_quant_dtype="int4",
            acc_dtype="bfloat16",
        )
        moe_adapter.build_moe(
            mesh=mesh,
            ep_axis="ep",
            tp_axis=None,
            activation="silu",
            sequence_parallel=False,
            scale_ndim=4,
            moe_plan=None,
            weight_quant_dtype=None,
            acc_dtype="float32",
        )
    finally:
        moe_adapter._build_moe_cached.cache_clear()

    names = [name for name, _ in registered]
    assert len(set(names)) == 4

    _, int4_f32_fn = registered[1]
    raw_w1 = jnp.array([[[0, 3], [-5, 7]]], dtype=jnp.int4)
    raw_w2 = jnp.array([[[-8, 1], [2, -1]]], dtype=jnp.int4)
    int4_f32_fn(
        jnp.zeros((1, 2), jnp.bfloat16),
        jnp.ones((1, 1), jnp.bfloat16),
        jnp.zeros((1, 1), jnp.int32),
        jax.lax.bitcast_convert_type(raw_w1, jnp.float4_e2m1fn),
        jax.lax.bitcast_convert_type(raw_w2, jnp.float4_e2m1fn),
        jnp.ones((1, 1, 1, 2), jnp.float32),
        jnp.ones((1, 1, 1, 2), jnp.float32),
        jnp.zeros((1,), jnp.int32),
    )

    assert len(modular_calls) == 1
    call = modular_calls[0]
    w1_passed = call["w1"]
    w2_passed = call["w2"]
    assert isinstance(w1_passed, jnp.ndarray)
    assert isinstance(w2_passed, jnp.ndarray)
    assert w1_passed.dtype == jnp.dtype(jnp.int4)
    assert w2_passed.dtype == jnp.dtype(jnp.int4)
    np.testing.assert_array_equal(np.asarray(w1_passed), np.asarray(raw_w1))
    np.testing.assert_array_equal(np.asarray(w2_passed), np.asarray(raw_w2))
    assert call["plan"] == moe_plan_lib.RoutingMoEPlan(
        gmm_plan=gmm_plan_lib.RoutingGmmPlan(acc_dtype=jnp.dtype(jnp.float32))
    )

    # Unset dtypes stay unset: FP8 weights reach tokamax untouched, with its
    # own plan. numpy reads None as float64, so these check identity.
    _, unset_fn = registered[0]
    w1_fp8 = jnp.zeros((1, 2, 2), jnp.float8_e4m3fn)
    w2_fp8 = jnp.zeros((1, 2, 2), jnp.float8_e4m3fn)
    unset_fn(
        jnp.zeros((1, 2), jnp.bfloat16),
        jnp.ones((1, 1), jnp.bfloat16),
        jnp.zeros((1, 1), jnp.int32),
        w1_fp8,
        w2_fp8,
        jnp.ones((1, 1, 1, 2), jnp.float32),
        jnp.ones((1, 1, 1, 2), jnp.float32),
        jnp.zeros((1,), jnp.int32),
    )
    assert len(modular_calls) == 2
    unset_call = modular_calls[1]
    assert unset_call["w1"] is w1_fp8
    assert unset_call["w2"] is w2_fp8
    assert unset_call["plan"] is None


# ---------------------------------------------------------------------------
# TPU kernel-vs-reference tests
# ---------------------------------------------------------------------------
def _dequant_4d(w: torch.Tensor, scale: torch.Tensor | None) -> torch.Tensor:
    """Dequantizes [E, K, N] with optional 4D [E, num_blocks, 1, N] scale."""
    wf = w.float()
    if scale is None:
        return wf
    e, k, n = wf.shape
    num_blocks = scale.shape[1]
    block_size = k // num_blocks
    return (wf.view(e, num_blocks, block_size, n) * scale.float()).view(e, k, n)


def _reference_moe(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
) -> torch.Tensor:
    """Float32 SiLU-gated MoE reference matching tokamax routing_moe."""
    xf = x.float()
    wf = topk_weights.float()
    w1f = _dequant_4d(w1, w1_scale)
    w2f = _dequant_4d(w2, w2_scale)
    half = w1f.shape[-1] // 2
    out = torch.zeros_like(xf)
    for t in range(xf.shape[0]):
        for k_idx in range(topk_ids.shape[1]):
            expert = int(topk_ids[t, k_idx].item())
            gate_up = xf[t] @ w1f[expert]
            activated = F.silu(gate_up[:half]) * gate_up[half:]
            out[t] += wf[t, k_idx] * (activated @ w2f[expert])
    return out


def _quantize_4d_fp8(
    weight: torch.Tensor, block_size: int | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantizes [E, K, N] float32 weights into FP8 with 4D [E, B, 1, N] scales."""
    e, k, n = weight.shape
    bs = k if block_size is None else block_size
    num_blocks = k // bs
    blocked = weight.view(e, num_blocks, bs, n)
    amax = blocked.abs().amax(dim=2, keepdim=True).clamp(min=1e-12)
    scale = amax / torch.finfo(torch.float8_e4m3fn).max
    q = (blocked / scale).to(torch.float8_e4m3fn).view(e, k, n)
    return q, scale.to(torch.float32)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "mode",
    ["bf16", "fp8_per_channel", "fp8_blockwise"],
)
def test_build_moe_tpu_matches_reference(mode: str) -> None:
    """Validates build_moe on TPU against a float32 PyTorch reference."""
    torch.default_generator.manual_seed(0)
    num_tokens, hidden, intermediate = 17, 256, 256
    num_experts, topk = 8, 2

    x_cpu = torch.randn(num_tokens, hidden, dtype=torch.bfloat16) * 0.5
    logits = torch.randn(num_tokens, num_experts)
    scores = logits.softmax(dim=-1)
    topk_w_cpu, topk_ids_cpu = torch.topk(scores, k=topk, dim=-1)
    topk_w_cpu = (topk_w_cpu / topk_w_cpu.sum(dim=-1, keepdim=True)).to(torch.bfloat16)
    topk_ids_cpu = topk_ids_cpu.to(torch.int32)

    w1_fp32 = torch.randn(num_experts, hidden, 2 * intermediate) * 0.1
    w2_fp32 = torch.randn(num_experts, intermediate, hidden) * 0.1

    if mode == "bf16":
        w1_cpu = w1_fp32.to(torch.bfloat16)
        w2_cpu = w2_fp32.to(torch.bfloat16)
        w1_scale_cpu = None
        w2_scale_cpu = None
        scale_ndim = None
        rtol, atol, max_rel_l2 = 2e-2, 2e-2, 1e-2
    else:
        block_size = None if mode == "fp8_per_channel" else 128
        w1_cpu, w1_scale_cpu = _quantize_4d_fp8(w1_fp32, block_size)
        w2_cpu, w2_scale_cpu = _quantize_4d_fp8(w2_fp32, block_size)
        scale_ndim = 4
        # W8A8 dynamically quantizes activations in FP8, so allow a wider
        # per-element bound while gating overall relative L2 error tightly.
        rtol, atol, max_rel_l2 = 1e-1, 1e-1, 5e-2

    expected = _reference_moe(
        x_cpu, topk_w_cpu, topk_ids_cpu, w1_cpu, w2_cpu, w1_scale_cpu, w2_scale_cpu
    )

    device = torch.device("tpu")
    mesh = jax.sharding.Mesh(np.array([jax.devices()[0]]), ("ep",))
    moe_fn, reduce_output = moe_adapter.build_moe(
        mesh=mesh,
        ep_axis=None,
        tp_axis=None,
        activation="silu",
        sequence_parallel=False,
        scale_ndim=scale_ndim,
        moe_plan=None,
    )
    assert reduce_output is True

    out = moe_fn(
        hidden_states=x_cpu.to(device),
        topk_weights=topk_w_cpu.to(device),
        topk_ids=topk_ids_cpu.to(device),
        w1=w1_cpu.to(device),
        w2=w2_cpu.to(device),
        w1_scale=None if w1_scale_cpu is None else w1_scale_cpu.to(device),
        w2_scale=None if w2_scale_cpu is None else w2_scale_cpu.to(device),
    )
    actual = out.cpu().float()
    rel_l2 = (actual - expected).norm() / expected.norm()
    assert rel_l2 < max_rel_l2
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


def _quantize_4d_int4(
    weight: torch.Tensor, group_size: int | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantizes [E, K, N] float32 weights into INT4 with 4D [E, B, 1, N] scales."""
    e, k, n = weight.shape
    gs = k if group_size is None else group_size
    blocked = weight.view(e, k // gs, gs, n)
    scale = (blocked.abs().amax(dim=2, keepdim=True) / 7.0).clamp(min=1e-12)
    q = torch.round(blocked / scale).clamp(-8, 7).to(torch.int8).view(e, k, n)
    return q, scale.to(torch.float32)


def _pack_signed_int4_words(q: torch.Tensor) -> torch.Tensor:
    """Packs [E, K, N] INT4 into [E, N, K / 8] int32 words of signed nibbles.

    That is the checkpoint's layout after the loader's offset-8 XOR, which is
    what the loader hands to _repack_int4_to_fp4_carrier.
    """
    nibbles = q.transpose(1, 2).to(torch.int32) & 0xF
    e, n, k = nibbles.shape
    nibbles = nibbles.reshape(e, n, k // 8, 8)
    words = torch.zeros(e, n, k // 8, dtype=torch.int32)
    for i in range(8):
        words |= nibbles[..., i] << (4 * i)
    return words


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("strategy", "group_size"),
    [("group", 128), ("channel", None)],
    ids=["group_128", "per_channel"],
)
def test_build_moe_tpu_int4_carrier_matches_reference(
    strategy: str, group_size: int | None
) -> None:
    """INT4 experts in the float4 carrier match a float32 reference.

    The compressed-tensors loader's repack runs on the TPU, and build_moe
    takes its dtypes from the quant method. The test starts from signed
    nibbles and builds the 4D scales itself, so the loader's offset-8 XOR and
    its scale reshape stay with the CPU tests. With groups of 128 inputs
    tokamax dequantizes the weights; with one scale per output channel it
    quantizes the activations to FP8 instead.
    """
    torch.default_generator.manual_seed(0)
    num_tokens, hidden, intermediate = 17, 256, 256
    num_experts, topk = 8, 2

    x_cpu = torch.randn(num_tokens, hidden, dtype=torch.bfloat16) * 0.5
    scores = torch.randn(num_tokens, num_experts).softmax(dim=-1)
    topk_w_cpu, topk_ids_cpu = torch.topk(scores, k=topk, dim=-1)
    topk_w_cpu = (topk_w_cpu / topk_w_cpu.sum(dim=-1, keepdim=True)).to(torch.bfloat16)
    topk_ids_cpu = topk_ids_cpu.to(torch.int32)

    w1_q, w1_scale_cpu = _quantize_4d_int4(
        torch.randn(num_experts, hidden, 2 * intermediate) * 0.1, group_size
    )
    w2_q, w2_scale_cpu = _quantize_4d_int4(
        torch.randn(num_experts, intermediate, hidden) * 0.1, group_size
    )
    expected = _reference_moe(
        x_cpu, topk_w_cpu, topk_ids_cpu, w1_q, w2_q, w1_scale_cpu, w2_scale_cpu
    )
    # Measured on TPU v8i with tokamax 0.0.20.dev20261218, the same on two runs:
    # relative L2 of 0.53% for groups of 128 and 3.7% per channel, and a worst
    # element at 0.40 and 0.52 of its tolerance. Each bound is about twice that.
    if strategy == "group":
        rtol, atol, max_rel_l2 = 2e-2, 2e-2, 1e-2
    else:
        rtol, atol, max_rel_l2 = 1e-1, 1e-1, 8e-2

    method = VllmCompressedTensorsW4A16MoEMethod(
        SimpleNamespace(
            num_bits=4,
            strategy=strategy,
            symmetric=True,
            actorder=None,
            group_size=group_size,
        ),
        None,
        SimpleNamespace(),
    )
    method.enable_routing_moe_weight_carrier()

    device = torch.device("tpu")
    w1 = _repack_int4_to_fp4_carrier(_pack_signed_int4_words(w1_q), device)
    w2 = _repack_int4_to_fp4_carrier(_pack_signed_int4_words(w2_q), device)
    assert w1.dtype == torch.float4_e2m1fn_x2
    assert w1.shape == (num_experts, hidden, intermediate)

    mesh = jax.sharding.Mesh(np.array([jax.devices()[0]]), ("ep",))
    moe_fn, reduce_output = moe_adapter.build_moe(
        mesh=mesh,
        ep_axis=None,
        tp_axis=None,
        activation="silu",
        sequence_parallel=False,
        scale_ndim=method.routing_moe_scale_ndim,
        moe_plan=None,
        weight_quant_dtype=method.routing_moe_weight_quant_dtype,
        acc_dtype=method.routing_moe_acc_dtype,
    )
    assert reduce_output is True

    out = moe_fn(
        hidden_states=x_cpu.to(device),
        topk_weights=topk_w_cpu.to(device),
        topk_ids=topk_ids_cpu.to(device),
        w1=w1,
        w2=w2,
        w1_scale=w1_scale_cpu.to(device),
        w2_scale=w2_scale_cpu.to(device),
    )
    actual = out.cpu().float()
    rel_l2 = (actual - expected).norm() / expected.norm()
    assert rel_l2 < max_rel_l2
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


# Two EP ranks, each a torchrun worker on one device of the multichip pod.
_EP_WORLD_SIZE = 2
# With torchrun_worker_env_in_child's 100 s, under the multichip lane's pytest
# --timeout=600.
_EP_LAUNCH_TIMEOUT_SECONDS = 480
_REPO_ROOT = Path(__file__).resolve().parents[3]


# Each entry holds mode, hidden size, FP8 block size, rtol, atol, and max rel L2.
# FP8 with hidden=512 exercises routing_moe's quantized remote-scatter path
# (which auto-enables for FP8 weights when hidden % 512 == 0).
_EP_SP_CASES: tuple[tuple[str, int, int | None, float, float, float], ...] = (
    ("bf16", 256, None, 2e-2, 2e-2, 1e-2),
    ("fp8_blockwise", 512, 128, 1e-1, 3e-1, 8e-2),
)


def _ep_sp_moe_check(rank: int) -> dict[str, dict[str, object]]:
    """One EP rank of `build_moe` with sequence parallelism on the real mesh.

    Every rank builds the global inputs from one seed, passes its own token
    and expert shards as serving does, and compares its output rows with the
    float32 reference rows of its tokens, for both BF16 and FP8 (hidden=512)
    under the default plan and remote scatter.
    """
    num_tokens, intermediate = 32, 256
    num_experts, topk = 8, 2
    local_tokens = num_tokens // _EP_WORLD_SIZE
    local_experts = num_experts // _EP_WORLD_SIZE
    tokens = slice(rank * local_tokens, (rank + 1) * local_tokens)
    experts = slice(rank * local_experts, (rank + 1) * local_experts)
    device = torch.device("tpu")
    mesh = build_mesh("ep")
    results: dict[str, dict[str, object]] = {}

    for mode, hidden, block_size, rtol, atol, _ in _EP_SP_CASES:
        gen = torch.Generator().manual_seed(0)
        x = (torch.randn(num_tokens, hidden, generator=gen) * 0.5).to(torch.bfloat16)
        scores = torch.randn(num_tokens, num_experts, generator=gen).softmax(dim=-1)
        topk_w, topk_ids = torch.topk(scores, k=topk, dim=-1)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True)).to(torch.bfloat16)
        topk_ids = topk_ids.to(torch.int32)
        w1_fp32 = (
            torch.randn(num_experts, hidden, 2 * intermediate, generator=gen) * 0.1
        )
        w2_fp32 = torch.randn(num_experts, intermediate, hidden, generator=gen) * 0.1

        w1_scale: torch.Tensor | None
        w2_scale: torch.Tensor | None
        scale_ndim: int | None
        if mode == "bf16":
            w1, w2 = w1_fp32.to(torch.bfloat16), w2_fp32.to(torch.bfloat16)
            w1_scale, w2_scale, scale_ndim = None, None, None
        else:
            w1, w1_scale = _quantize_4d_fp8(w1_fp32, block_size)
            w2, w2_scale = _quantize_4d_fp8(w2_fp32, block_size)
            scale_ndim = 4
        expected = _reference_moe(x, topk_w, topk_ids, w1, w2, w1_scale, w2_scale)

        for remote_scatter in (False, True):
            moe_fn, reduce_output = moe_adapter.build_moe(
                mesh=mesh,
                ep_axis="ep",
                tp_axis=None,
                activation="silu",
                sequence_parallel=True,
                scale_ndim=scale_ndim,
                remote_scatter=remote_scatter,
            )
            out = moe_fn(
                hidden_states=x[tokens].to(device),
                topk_weights=topk_w[tokens].to(device),
                topk_ids=topk_ids[tokens].to(device),
                w1=w1[experts].to(device),
                w2=w2[experts].to(device),
                w1_scale=None if w1_scale is None else w1_scale[experts].to(device),
                w2_scale=None if w2_scale is None else w2_scale[experts].to(device),
                ep_shard_idx=torch.tensor([rank], dtype=torch.int32).to(device),
            )
            actual = out.cpu().float()
            want = expected[tokens]
            results[f"{mode},remote_scatter={remote_scatter}"] = {
                "reduce_output": reduce_output,
                "shape": list(actual.shape),
                "rel_l2": float((actual - want).norm() / want.norm()),
                "allclose": torch.allclose(actual, want, rtol=rtol, atol=atol),
            }
    return results


# multichip, not tpu_test: on the single-chip pod, the next process that
# initializes the TPU after a two-rank job can stall for minutes (#4405).
@pytest.mark.multichip
@pytest.mark.spawns_tpu_workers
def test_build_moe_ep_sp_matches_reference_on_two_ranks(tmp_path: Path) -> None:
    """EP=2 with sequence parallelism matches the reference on two real ranks.

    Covers BF16 and FP8 (hidden=512, quantized remote scatter) under both the
    default plan and `remote_scatter=True`, whose output rows reach their
    token's rank by remote scatter instead of a reduce-scatter.
    """
    # Imported here like the other torchrun tests: the worker script adds the
    # repo root to sys.path first.
    from tests.distributed.tpu_test_utils import (  # noqa: PLC0415
        launch_torchrun_workers,
        read_worker_results,
        torchrun_worker_env_in_child,
    )

    result_dir = tmp_path / "ep_sp_moe"
    result_dir.mkdir()
    completed = launch_torchrun_workers(
        Path(__file__).resolve(),
        result_dir,
        world_size=_EP_WORLD_SIZE,
        # In a child: the lane's other tests launch eight ranks.
        env=torchrun_worker_env_in_child(_EP_WORLD_SIZE, tmp_path),
        cwd=_REPO_ROOT,
        timeout=_EP_LAUNCH_TIMEOUT_SECONDS,
    )
    expected_cases = {
        f"{mode},remote_scatter={remote_scatter}": ([16, hidden], max_rel_l2)
        for mode, hidden, _, _, _, max_rel_l2 in _EP_SP_CASES
        for remote_scatter in (False, True)
    }
    for result in read_worker_results(result_dir, _EP_WORLD_SIZE, completed):
        assert set(result["check"]) == set(expected_cases), result
        for plan, case in result["check"].items():
            expected_shape, max_rel_l2 = expected_cases[plan]
            where = (result["rank"], plan, case)
            assert case["reduce_output"] is True, where
            assert case["shape"] == expected_shape, where
            assert case["rel_l2"] < max_rel_l2, where
            assert case["allclose"], where


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--result-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.worker:
        # Run as a script: the repo root is not on sys.path.
        sys.path.insert(0, str(_REPO_ROOT))
        from tests.distributed.tpu_test_utils import run_torchrun_worker

        run_torchrun_worker(args.result_dir, _ep_sp_moe_check)
