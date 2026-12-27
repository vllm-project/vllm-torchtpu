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
"""Pin upstream Qwen3.5 MoE forwards and verify trace-stable SP forward patch."""

import contextlib
import hashlib
import inspect
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import vllm
from vllm.model_executor.models import qwen3_5, qwen3_next

import vllm_torchtpu.envs as envs
from vllm_torchtpu.layers.adapter import routing_moe
from vllm_torchtpu.models.vllm import qwen3_next_patch as patch_mod
from vllm_torchtpu.models.vllm.qwen3_5_mtp import UPSTREAM_PREDICTOR_FORWARD
from vllm_torchtpu.models.vllm.qwen3_next_patch import (
    UPSTREAM_DECODER_LAYER_FORWARD,
    UPSTREAM_MODEL_FORWARD,
    _check_tokens_divide_by_tp,
    maybe_patch_qwen3_next,
    patched_decoder_layer_forward,
)

# The patched copies track vLLM v0.34.0 (pyproject.toml pin).
PINNED_VLLM_VERSION = "0.34.0"
PINNED_DECODER_LAYER_HASH = (
    "359c047f120f585e0c519a3bc438f037f996f4d48c7b64495dadddc59a709b4a"
)
PINNED_MODEL_FORWARD_HASH = (
    "a9c1265f14e88e54138394b9038db621813bb6357a9077ad50d1691db0ac4398"
)
# qwen3_5_mtp.py replaces this upstream drafter forward with a copy that
# keeps its SP chunk before the MTP layer and all-gather after the final
# norm, which is what lets tpu_platform admit MTP under SP.
PINNED_QWEN3_5_MTP_FORWARD_HASH = (
    "af988ccd1ba49bf2953bb9858d7a2082c405d260d2ebb64413c6707c34a80d22"
)
requires_pinned_vllm = pytest.mark.skipif(
    vllm.__version__ != PINNED_VLLM_VERSION,
    reason=f"patched forwards are copies of vLLM {PINNED_VLLM_VERSION}",
)


@requires_pinned_vllm
def test_upstream_qwen3_next_forward_unchanged():
    """Fail when upstream vLLM modifies either method, requiring a re-sync."""
    actual_decoder_hash = hashlib.sha256(
        inspect.getsource(UPSTREAM_DECODER_LAYER_FORWARD).encode("utf-8")
    ).hexdigest()
    assert actual_decoder_hash == PINNED_DECODER_LAYER_HASH, (
        "Upstream Qwen3NextDecoderLayer.forward has drifted. "
        "Re-sync src/vllm_torchtpu/models/vllm/qwen3_next_patch.py."
    )

    actual_model_hash = hashlib.sha256(
        inspect.getsource(UPSTREAM_MODEL_FORWARD).encode("utf-8")
    ).hexdigest()
    assert actual_model_hash == PINNED_MODEL_FORWARD_HASH, (
        "Upstream Qwen3NextModel.forward has drifted. "
        "Re-sync src/vllm_torchtpu/models/vllm/qwen3_next_patch.py."
    )


@requires_pinned_vllm
def test_upstream_qwen3_5_mtp_forward_unchanged():
    """Pin the upstream Qwen3.5 drafter forward that qwen3_5_mtp.py copies."""
    source = inspect.getsource(UPSTREAM_PREDICTOR_FORWARD)
    actual_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()
    assert actual_hash == PINNED_QWEN3_5_MTP_FORWARD_HASH, (
        "Upstream Qwen3_5MultiTokenPredictor.forward has drifted. Re-sync "
        "src/vllm_torchtpu/models/vllm/qwen3_5_mtp.py and re-check that it "
        "still chunks and all-gathers under SP before admitting MTP in "
        "tpu_platform.py."
    )


def test_qwen3_5_inherits_forwards():
    """Verify Qwen3.5 classes inherit the patched Qwen3Next forwards."""

    assert (
        qwen3_5.Qwen3_5DecoderLayer.forward is qwen3_next.Qwen3NextDecoderLayer.forward
    )
    assert qwen3_5.Qwen3_5Model.forward is qwen3_next.Qwen3NextModel.forward


def test_moe_block_accepts_already_sequence_parallel():
    """Verify Qwen3NextSparseMoeBlock.forward still accepts the SP keyword."""
    params = inspect.signature(qwen3_next.Qwen3NextSparseMoeBlock.forward).parameters
    assert "already_sequence_parallel" in params


def test_patched_decoder_layer_forward_parity():
    """Verify patched forward matches upstream output on the non-SP branch."""

    class DummyLayer:
        def __init__(self):
            self.use_attn_reduce_scatter_for_moe = False
            self.layer_type = "linear_attention"
            self.layer_scale = False

        def input_layernorm(self, x, residual=None):
            if residual is None:
                return x * 1.05
            return x * 1.05, residual + x * 0.05

        def linear_attn(self, hidden_states):
            return hidden_states + 1.0

        def post_attention_layernorm(self, x, residual):
            return x * 1.1, residual + x * 0.1

        def mlp(self, x, already_sequence_parallel=False):
            return x * 2.0

    layer = DummyLayer()
    hidden = torch.randn(8, 64)
    residual = torch.randn(8, 64)
    positions = torch.arange(8)

    patched_h, patched_r = patched_decoder_layer_forward(
        layer, hidden, residual, positions
    )
    upstream_h, upstream_r = UPSTREAM_DECODER_LAYER_FORWARD(
        layer, hidden, residual, positions
    )
    torch.testing.assert_close(patched_h, upstream_h)
    torch.testing.assert_close(patched_r, upstream_r)


def test_patched_decoder_layer_forward_sequence_parallel(monkeypatch):
    """Verify the SP branch runs all-gather, narrow, reduce-scatter, and SP MLP."""

    tp = 2
    monkeypatch.setattr(
        patch_mod,
        "tensor_model_parallel_all_gather",
        lambda x, dim=0: torch.cat([x] * tp, dim=dim),
    )
    monkeypatch.setattr(
        patch_mod,
        "tensor_model_parallel_reduce_scatter",
        lambda x, dim=0: x.narrow(dim, 0, x.shape[dim] // tp) * tp,
    )
    monkeypatch.setattr(
        patch_mod,
        "get_tensor_model_parallel_world_size",
        lambda: tp,
    )

    mlp_kwargs: list[dict[str, object]] = []

    class DummyLayer:
        use_attn_reduce_scatter_for_moe = True
        layer_type = "linear_attention"
        layer_scale = False

        def input_layernorm(self, x, residual=None):
            return x * 1.05 if residual is None else (x * 1.05, residual + x * 0.05)

        def linear_attn(self, hidden_states):
            return hidden_states + 1.0

        def post_attention_layernorm(self, x, residual):
            return x * 1.1, residual + x * 0.1

        def mlp(self, x, **kwargs):
            mlp_kwargs.append(kwargs)
            return x * 2.0

    layer = DummyLayer()
    num_tokens = 8
    hidden = torch.randn(num_tokens // tp, 64)
    residual = torch.randn(num_tokens // tp, 64)
    positions = torch.arange(num_tokens)

    patched_h, patched_r = patched_decoder_layer_forward(
        layer, hidden, residual, positions
    )

    normed = hidden * 1.05
    expected_r = residual + hidden * 0.05
    attn_shard = (normed + 1.0) * tp
    expected_h = (attn_shard * 1.1) * 2.0
    expected_r = expected_r + attn_shard * 0.1

    assert patched_h.shape == (num_tokens // tp, 64)
    assert patched_r.shape == (num_tokens // tp, 64)
    torch.testing.assert_close(patched_h, expected_h)
    torch.testing.assert_close(patched_r, expected_r)
    assert mlp_kwargs == [{"already_sequence_parallel": True}]


@pytest.mark.parametrize(
    "num_tokens, takes_packed, want_packed",
    [(64, True, True), (32, True, False), (64, False, False)],
    ids=["packed", "below_min_bytes", "mixer_declines"],
)
def test_sharded_forward_gathers_packed_fp8_for_a_mixer_that_takes_it(
    monkeypatch, num_tokens, takes_packed, want_packed
):
    """The mixer's input is all-gathered as packed FP8 rows when its input
    projections take them and the gather moves PACKED_GATHER_MIN_BYTES."""
    tp = 2
    monkeypatch.setattr(envs, "TPU_MOE_SEQUENCE_PARALLEL_MIN_TOKENS", 0)
    # 64 tokens of 64 + 128 bytes each.
    monkeypatch.setattr(patch_mod, "PACKED_GATHER_MIN_BYTES", 64 * (64 + 128))
    monkeypatch.setattr(patch_mod, "get_tensor_model_parallel_world_size", lambda: tp)
    monkeypatch.setattr(
        patch_mod,
        "tensor_model_parallel_all_gather",
        lambda x, dim=0: torch.cat([x] * tp, dim=dim),
    )
    monkeypatch.setattr(
        patch_mod,
        "tensor_model_parallel_reduce_scatter",
        lambda x, dim=0: x.narrow(dim, 0, x.shape[dim] // tp),
    )
    from vllm_torchtpu.layers.adapter import dense_sequence_parallel

    packed_inputs = []

    def fake_packed_gather(x_shard, n):
        packed_inputs.append((x_shard, n))
        return SimpleNamespace(rows=torch.cat([x_shard] * tp))

    monkeypatch.setattr(
        dense_sequence_parallel, "all_gather_packed_block_fp8", fake_packed_gather
    )
    seen = []

    class LinearAttn:
        def takes_packed_block_fp8_input(self):
            return takes_packed

        def __call__(self, hidden_states):
            seen.append(hidden_states)
            rows = getattr(hidden_states, "rows", hidden_states)
            return rows.to(torch.float32)

    class DummyLayer:
        use_attn_reduce_scatter_for_moe = True
        layer_type = "linear_attention"
        layer_scale = False
        linear_attn = LinearAttn()

        def input_layernorm(self, x, residual=None):
            return x if residual is None else (x, residual)

        def post_attention_layernorm(self, x, residual):
            return x, residual

        def mlp(self, x, **kwargs):
            return x

    hidden = torch.randn(num_tokens // tp, 64).to(torch.bfloat16)
    patched_decoder_layer_forward(DummyLayer(), hidden, None, torch.arange(num_tokens))

    assert len(seen) == 1
    if want_packed:
        assert packed_inputs == [(hidden, num_tokens)]
        assert isinstance(seen[0], SimpleNamespace)
    else:
        assert packed_inputs == []
        assert isinstance(seen[0], torch.Tensor)
        assert seen[0].shape == (num_tokens, 64)


@pytest.mark.parametrize(
    "min_tokens, num_tokens, want",
    [(0, 64, True), (256, 128, False), (256, 256, True)],
    ids=["off", "below", "at"],
)
def test_shards_tokens(monkeypatch, min_tokens, num_tokens, want):
    monkeypatch.setattr(envs, "TPU_MOE_SEQUENCE_PARALLEL_MIN_TOKENS", min_tokens)
    assert patch_mod.shards_tokens(num_tokens) is want


def test_patched_decoder_layer_forward_replicated_tokens(monkeypatch):
    """Below the threshold the layer keeps every token: attention all-reduces,
    nothing is gathered, and the MLP runs inside replicated_tokens()."""
    tp = 2
    monkeypatch.setattr(envs, "TPU_MOE_SEQUENCE_PARALLEL_MIN_TOKENS", 16)

    def no_gather(*_args, **_kwargs):
        raise AssertionError("replicated tokens need no all-gather")

    monkeypatch.setattr(patch_mod, "tensor_model_parallel_all_gather", no_gather)
    monkeypatch.setattr(patch_mod, "tensor_model_parallel_reduce_scatter", no_gather)
    monkeypatch.setattr(patch_mod, "tensor_model_parallel_all_reduce", lambda x: x * tp)
    seen: list[tuple[bool, dict[str, object]]] = []

    class DummyLayer:
        use_attn_reduce_scatter_for_moe = True
        layer_type = "linear_attention"
        layer_scale = False

        def input_layernorm(self, x, residual=None):
            return x * 1.05 if residual is None else (x * 1.05, residual + x * 0.05)

        def linear_attn(self, hidden_states):
            return hidden_states + 1.0

        def post_attention_layernorm(self, x, residual):
            return x * 1.1, residual + x * 0.1

        def mlp(self, x, **kwargs):
            seen.append((routing_moe._replicated_tokens, kwargs))
            return x * 2.0

    num_tokens = 8
    hidden = torch.randn(num_tokens, 64)
    residual = torch.randn(num_tokens, 64)
    patched_h, patched_r = patched_decoder_layer_forward(
        DummyLayer(), hidden, residual, torch.arange(num_tokens)
    )

    attn = (hidden * 1.05 + 1.0) * tp
    torch.testing.assert_close(patched_h, attn * 1.1 * 2.0)
    torch.testing.assert_close(patched_r, residual + hidden * 0.05 + attn * 0.1)
    assert seen == [(True, {"already_sequence_parallel": True})]
    assert not routing_moe._replicated_tokens


class _TailRunner:
    """A MoE runner that runs the post-attention tail."""

    def __init__(self, seen):
        self.seen = seen

    def post_attention_tail_in_op(self, hidden_states):
        return routing_moe._replicated_tokens

    def forward_post_attention_tail(
        self, partial, residual, norm_weight, next_norm_weight=None
    ):
        self.seen.append((routing_moe._replicated_tokens, norm_weight))
        if next_norm_weight is not None:
            return (residual + partial) * next_norm_weight, residual + partial
        return partial * 2.0, residual + partial


def test_patched_decoder_layer_forward_post_attention_tail(monkeypatch):
    """A bucket whose runner runs the post-attention tail hands it the
    partial rows: no separate all-reduce or norm, the tail inside
    replicated_tokens()."""
    monkeypatch.setattr(envs, "TPU_MOE_SEQUENCE_PARALLEL_MIN_TOKENS", 16)

    def refuse(*_args, **_kwargs):
        raise AssertionError("the tail runs the all-reduce")

    monkeypatch.setattr(patch_mod, "tensor_model_parallel_all_reduce", refuse)
    seen = []
    norm_weight = torch.ones(64)

    class DummyLayer:
        use_attn_reduce_scatter_for_moe = True
        layer_type = "linear_attention"
        layer_scale = False

        def __init__(self):
            self.mlp = torch.nn.Module()
            self.mlp.experts = _TailRunner(seen)
            self.post_attention_layernorm = torch.nn.Module()
            self.post_attention_layernorm.weight = norm_weight

        def input_layernorm(self, x, residual=None):
            return x * 1.05, residual + x * 0.05

        def linear_attn(self, hidden_states):
            return hidden_states + 1.0

    hidden, residual = torch.randn(8, 64), torch.randn(8, 64)
    out, new_residual = patched_decoder_layer_forward(
        DummyLayer(), hidden, residual, torch.arange(8)
    )
    partial = hidden * 1.05 + 1.0
    torch.testing.assert_close(out, partial * 2.0)
    torch.testing.assert_close(new_residual, residual + hidden * 0.05 + partial)
    assert seen == [(True, norm_weight)]
    # With the next layer's input norm the layer returns that layer's input.
    next_norm = torch.nn.Module()
    next_norm.weight = torch.full((64,), 3.0)
    out, new_residual = patched_decoder_layer_forward(
        DummyLayer(), hidden, residual, torch.arange(8), next_input_layernorm=next_norm
    )
    torch.testing.assert_close(new_residual, residual + hidden * 0.05 + partial)
    torch.testing.assert_close(out, new_residual * 3.0)
    # A layer whose input is already normalized skips its input norm.
    out, new_residual = patched_decoder_layer_forward(
        DummyLayer(), hidden, residual, torch.arange(8), input_normed=True
    )
    torch.testing.assert_close(out, (hidden + 1.0) * 2.0)
    torch.testing.assert_close(new_residual, residual + hidden + 1.0)


class _Norm(torch.nn.Module):
    """Reads its weight, then the residual, as GemmaRMSNorm does."""

    def __init__(self, hidden):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(hidden), requires_grad=False)

    def forward(self, x, residual):
        w = self.weight.float() + 1.0
        return x * w, residual + x


def _param(*shape):
    return torch.nn.Parameter(torch.randn(*shape), requires_grad=False)


# The step state the sequence-parallel context reads (a graph input).
_SP_TOKENS = torch.tensor([8])


class _Linear(torch.nn.Module):
    def __init__(self, *shape, scale=False):
        super().__init__()
        self.weight = _param(*shape)
        if scale:
            self.weight_scale = _param(1, shape[0])


class _ParamRunner(torch.nn.Module):
    """VllmMoERunner's tail path (the real `forward_post_attention_tail`) on
    parameters, and the sharded-token MoE forward reading them in upstream's
    order: router gate, the SP context's token counts, shared gate_up, shared
    down, shared gate, routed experts."""

    def __init__(self, hidden=64, experts=16, inter=32):
        super().__init__()
        self.gate = _Linear(hidden, experts)
        self.routed_experts = torch.nn.Module()
        self.routed_experts.w13_weight = _param(hidden, inter)
        self.routed_experts._ensure_moe_quant_config_init = lambda: None
        mlp = torch.nn.Module()
        mlp.gate_up_proj = _Linear(hidden, 2 * inter, scale=True)
        mlp.down_proj = _Linear(inter, hidden)
        mlp.expert_gate = _Linear(hidden, 1)
        self._shared_experts = torch.nn.Module()
        self._shared_experts._layer = mlp
        self.router = SimpleNamespace(prepare_monolithic_logits=lambda x: x)
        self._tail_eps = 1e-6
        self._tail_next_eps = 1e-6

    @contextlib.contextmanager
    def _sequence_parallel_context(self):
        yield _SP_TOKENS + 0

    def _maybe_add_zero_expert_output(self, out):
        return out

    def post_attention_tail_in_op(self, hidden_states):
        return routing_moe._replicated_tokens

    def forward_post_attention_tail(
        self, partial, residual, norm_weight, next_norm_weight=None
    ):
        from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import VllmMoERunner

        return VllmMoERunner.forward_post_attention_tail(
            self, partial, residual, norm_weight, next_norm_weight
        )

    def post_attention_tail_takes_next_norm(self, hidden_states):
        return routing_moe._replicated_tokens

    def sharded(self, x):
        mlp = self._shared_experts._layer
        logits = x @ self.gate.weight
        with self._sequence_parallel_context() as tokens:
            gu = (x @ mlp.gate_up_proj.weight) * mlp.gate_up_proj.weight_scale
            shared = gu[:, : gu.shape[1] // 2] @ mlp.down_proj.weight
            gated = shared * torch.sigmoid(x @ mlp.expert_gate.weight)
            routed = x @ self.routed_experts.w13_weight
        return gated + routed.sum() + logits.sum() + tokens.sum()


class _ParamLayer(torch.nn.Module):
    use_attn_reduce_scatter_for_moe = True
    layer_type = "linear_attention"
    layer_scale = False

    def __init__(self, hidden=64):
        super().__init__()
        self.post_attention_layernorm = _Norm(hidden)
        self.mlp = torch.nn.Module()
        self.mlp.experts = _ParamRunner(hidden)
        self.mlp.forward = lambda x, **kwargs: self.mlp.experts.sharded(x)

    def input_layernorm(self, x, residual=None):
        return x * 1.05, residual + x * 0.05

    def linear_attn(self, hidden_states):
        return hidden_states + 1.0


def _subgraph_inputs(layer, num_tokens, rows, next_norm=None):
    """The inputs a split subgraph of the layer's compiled graph takes, in
    order (vLLM splits with keep_original_order), but the hidden states.
    With `next_norm`, the next layer's input norm follows the layer: fused
    into it where the bucket's tail takes it, else after it."""
    from torch.fx.passes.split_module import split_module

    def forward(layer, hidden, residual, positions):
        if next_norm is None:
            return patched_decoder_layer_forward(layer, hidden, residual, positions)
        if patch_mod.fuses_next_input_norm(layer, hidden, positions.shape[-1]):
            return patched_decoder_layer_forward(
                layer, hidden, residual, positions, next_input_layernorm=next_norm
            )
        hidden, residual = patched_decoder_layer_forward(
            layer, hidden, residual, positions
        )
        return next_norm(hidden, residual)

    seen = []

    def backend(gm, example_inputs):
        sub = split_module(gm, None, lambda node: 0, keep_original_order=True)
        names = [n.target for n in sub.submod_0.graph.nodes if n.op == "placeholder"]
        seen.extend(t for t in names if "hidden" not in t)
        return gm

    torch._dynamo.reset()
    hidden, residual = torch.randn(rows, 64), torch.randn(rows, 64)
    torch.compile(forward, backend=backend, fullgraph=True)(
        layer, hidden, residual, torch.arange(num_tokens)
    )
    return seen


def test_tail_and_sharded_traces_take_inputs_in_one_order(monkeypatch):
    """shape_variants hands a bucket between the replicated- and sharded-token
    traces only when their split subgraphs take the same inputs in the same
    order: the tail's all-reduce reads every weight at once, so the tail
    path must first read each where the sharded path does."""
    from vllm_torchtpu.distributed import staged_all_reduce

    tp = 2
    layer = _ParamLayer()
    monkeypatch.setattr(envs, "TPU_MOE_SEQUENCE_PARALLEL_MIN_TOKENS", 16)
    monkeypatch.setattr(
        patch_mod.shape_variants, "can_branch_on_token_count", lambda: True
    )
    monkeypatch.setattr(patch_mod, "get_tensor_model_parallel_world_size", lambda: tp)
    monkeypatch.setattr(
        patch_mod,
        "tensor_model_parallel_all_gather",
        lambda x, dim=0: torch.cat([x] * tp, dim=dim),
    )
    monkeypatch.setattr(
        patch_mod,
        "tensor_model_parallel_reduce_scatter",
        lambda x, dim=0: x.narrow(dim, 0, x.shape[dim] // tp),
    )

    def tail(ranks, x, residual, norm_w, eps, gate_w, sg_w, padding):
        # Reads the weights in another order than the anchors' (as the op
        # takes them): the anchors must decide the order.
        return residual + x, x * norm_w, x @ gate_w, x @ sg_w

    def routed(layer_, normed, logits, shared):
        gu = normed @ shared.w13 * shared.w13_scale
        shared_out = gu[:, : shared.w2.shape[0]] @ shared.w2 * shared.gate
        out = normed @ layer_.w13_weight @ shared.w2 + logits.sum() + shared_out
        if shared.norm_weight is None:
            return out
        return shared.residual + out, out * shared.norm_weight

    monkeypatch.setattr(staged_all_reduce, "staged_all_reduce_tail", tail)
    monkeypatch.setattr(routing_moe, "routing_moe_from_logits", routed)
    group = SimpleNamespace(ranks=[0, 1])
    monkeypatch.setattr("vllm.distributed.get_tp_group", lambda: group)
    replicated = _subgraph_inputs(layer, num_tokens=8, rows=8)
    sharded = _subgraph_inputs(layer, num_tokens=32, rows=16)
    assert len(replicated) >= 9, replicated
    assert replicated == sharded
    # The next layer's input norm in the tail's gather reads its weight where
    # the sharded trace's next layer does.
    next_norm = _Norm(64)
    replicated = _subgraph_inputs(layer, num_tokens=8, rows=8, next_norm=next_norm)
    sharded = _subgraph_inputs(layer, num_tokens=32, rows=16, next_norm=next_norm)
    assert len(replicated) >= 10, replicated
    assert replicated == sharded


def test_check_tokens_divide_by_tp():
    """Divisibility check passes when divisible, raises RuntimeError when not."""
    patch_target = (
        "vllm_torchtpu.models.vllm.qwen3_next_patch."
        "get_tensor_model_parallel_world_size"
    )
    with patch(patch_target, return_value=8):
        _check_tokens_divide_by_tp(16)
        _check_tokens_divide_by_tp(8)
        with pytest.raises(RuntimeError):
            _check_tokens_divide_by_tp(7)


def test_forward_patch_skipped_with_flag_off(monkeypatch):
    """When TPU_MOE_SEQUENCE_PARALLEL=0, methods remain the upstream objects."""
    monkeypatch.setattr(envs, "TPU_MOE_SEQUENCE_PARALLEL", False)
    result = maybe_patch_qwen3_next()
    assert result is None
    assert qwen3_next.Qwen3NextDecoderLayer.forward is UPSTREAM_DECODER_LAYER_FORWARD
    assert qwen3_next.Qwen3NextModel.forward is UPSTREAM_MODEL_FORWARD


def test_forward_patch_applied(monkeypatch):
    """With the flag on, the inherited Qwen3.5 forwards are replaced."""
    monkeypatch.setattr(envs, "TPU_MOE_SEQUENCE_PARALLEL", True)
    monkeypatch.setattr(
        qwen3_next.Qwen3NextDecoderLayer,
        "forward",
        UPSTREAM_DECODER_LAYER_FORWARD,
    )
    monkeypatch.setattr(qwen3_next.Qwen3NextModel, "forward", UPSTREAM_MODEL_FORWARD)

    result = maybe_patch_qwen3_next()
    assert result is None
    assert (
        qwen3_next.Qwen3NextDecoderLayer.forward is not UPSTREAM_DECODER_LAYER_FORWARD
    )
    assert qwen3_next.Qwen3NextModel.forward is not UPSTREAM_MODEL_FORWARD


def test_model_forward_hands_the_next_input_norm_to_fusing_layers(monkeypatch):
    """A layer whose bucket fuses the next input norm gets that norm (the
    next layer's, or the final one) and the next layer runs on normalized
    rows; the final norm is then skipped."""
    from vllm_torchtpu.models.vllm.qwen3_next_patch import patched_model_forward

    calls = []

    class Layer:
        def __init__(self, fuses):
            self.fuses = fuses
            self.input_layernorm = object()

        def __call__(self, **kwargs):
            calls.append((self, kwargs))
            return kwargs["hidden_states"] + 1, kwargs["hidden_states"]

    layers = [Layer(True), Layer(False), Layer(True)]
    norm_calls = []

    def final_norm(hidden, residual):
        norm_calls.append(hidden)
        return hidden * 10, residual

    model = SimpleNamespace(
        layers=layers,
        start_layer=0,
        end_layer=3,
        norm=final_norm,
        aux_hidden_state_layers=(),
        use_sequence_parallel=False,
        embed_input_ids=lambda ids: torch.zeros(4, 8),
        _maybe_add_hidden_state=lambda aux, *a: aux,
    )
    pp = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    monkeypatch.setattr(patch_mod, "get_pp_group", lambda: pp)
    monkeypatch.setattr(
        patch_mod, "fuses_next_input_norm", lambda layer, h, n: layer.fuses
    )
    out = patched_model_forward(
        model, torch.zeros(4, dtype=torch.long), torch.arange(4)
    )
    assert [k["next_input_layernorm"] for _, k in calls] == [
        layers[1].input_layernorm,
        None,
        final_norm,
    ]
    assert [k["input_normed"] for _, k in calls] == [False, True, False]
    assert not norm_calls  # the last layer ran the final norm
    torch.testing.assert_close(out, torch.full((4, 8), 3.0))
    # Without the last layer's fusion the final norm runs.
    layers[2].fuses = False
    calls.clear()
    out = patched_model_forward(
        model, torch.zeros(4, dtype=torch.long), torch.arange(4)
    )
    torch.testing.assert_close(out, torch.full((4, 8), 30.0))
