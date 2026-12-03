# SPDX-License-Identifier: Apache-2.0
"""TPU_MK_CAPTURE: off leaves the traced program alone; on, the step writes
each tap with the tensor it names."""

import dataclasses
import types

import pytest
import torch
from torch import nn

from vllm_torchtpu import mk_envs as envs
from vllm_torchtpu.runner import mk_capture

H, E, K, SEL, ROWS = 16, 8, 2, 4, 12


def _shell(cls, **attrs):
    """An instance of a served class built without its __init__ (which needs a
    VllmConfig and process groups), carrying only what its forward reads."""
    m = nn.Module.__new__(cls)
    nn.Module.__init__(m)
    for k, v in attrs.items():
        setattr(m, k, v)
    return m


class _Norm(nn.Module):
    def forward(self, x, residual=None):
        if residual is None:
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        s = x + residual
        return s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + 1e-6), s


class _Linear(nn.Module):
    def __init__(self, i, o, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.weight = nn.Parameter(torch.randn(o, i, generator=g) / i**0.5)

    def forward(self, x):
        return x @ self.weight.t(), None


class _Mla(nn.Module):
    """Stands in for the MLA wrapper: an indexer pick, then a projection."""

    def __init__(self, seed, indexer):
        super().__init__()
        self.proj = _Linear(H, H, seed)
        self.indexer = indexer

    def forward(self, positions, x, llama_4_scaling=None):
        if self.indexer is not None:
            topk = torch.argsort(x, dim=-1, descending=True)[:, :SEL].to(torch.int32)
            self.indexer._write_topk_rows(x.shape[0], topk)
        return self.proj(x)[0]


class _Experts(nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.gate = _Linear(H, E, seed)
        self.up = _Linear(H, H, seed + 1)

    def forward(self, hidden_states, router_logits):
        from vllm_torchtpu.layers.adapter import moe_tp_decode

        logits = self.gate(hidden_states)[0].float()
        return moe_tp_decode.moe_tp_decode_forward(None, self, hidden_states, logits)


def _layer(idx, moe, indexed):
    from vllm.model_executor.models import deepseek_v2 as dsv2

    from vllm_torchtpu.layers.adapter.custom_ops import mla_attention_op as mla_op

    indexer = (
        _shell(mla_op.VllmTPUSparseAttnIndexer, topk_tokens=SEL) if indexed else None
    )
    attn = _shell(dsv2.DeepseekV2MLAAttention, mla_attn=_Mla(10 + idx, indexer))
    if moe:
        mlp = _shell(
            dsv2.DeepseekV2MoE, is_sequence_parallel=False, experts=_Experts(20 + idx)
        )
    else:
        mlp = _shell(
            dsv2.DeepseekV2MLP,
            gate_up_proj=_Linear(H, 2 * H, 30 + idx),
            act_fn=lambda gu: torch.nn.functional.silu(gu[..., :H]) * gu[..., H:],
            down_proj=_Linear(H, H, 40 + idx),
        )
    return _shell(
        dsv2.DeepseekV2DecoderLayer,
        layer_idx=idx,
        use_mha=False,
        use_sequence_parallel_moe=False,
        routed_scaling_factor=1.0,
        input_layernorm=_Norm(),
        post_attention_layernorm=_Norm(),
        self_attn=attn,
        mlp=mlp,
    )


class _Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = types.SimpleNamespace(
            hidden_size=H, n_routed_experts=E, num_experts_per_tok=K
        )
        self.embed_tokens = nn.Embedding(32, H)
        torch.nn.init.normal_(
            self.embed_tokens.weight, generator=torch.Generator().manual_seed(1)
        )
        self.layers = nn.ModuleList(
            [_layer(0, False, True), _layer(1, True, False), _layer(2, True, True)]
        )

    def forward(self, ids, positions):
        h, r = self.embed_tokens(ids), None
        for layer in self.layers:
            h, r = layer(positions, h, r, None)
        return h + r


class _Lm(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _Backbone()

    def forward(self, ids, positions):
        return self.model(ids, positions)


@pytest.fixture
def stubs(monkeypatch):
    """The kernels behind the router and indexer taps, replaced by CPU stand-ins
    before the capture wraps them."""
    from vllm_torchtpu.layers.adapter import moe_tp_decode
    from vllm_torchtpu.layers.adapter.custom_ops import mla_attention_op as mla_op

    monkeypatch.setattr(
        moe_tp_decode,
        "moe_tp_decode_forward",
        lambda qm, layer, x, logits: layer.up(x)[0] * logits.sum(-1, keepdim=True),
    )
    monkeypatch.setattr(
        mla_op.VllmTPUSparseAttnIndexer,
        "_write_topk_rows",
        lambda self, n, topk: topk[:n],
    )
    yield
    mk_capture._unpatch_classes()


def _graph_code(fn, *args):
    codes = []

    def backend(gm, example_inputs):
        codes.append([(n.op, str(n.target)) for n in gm.graph.nodes])
        return gm.forward

    torch._dynamo.reset()
    out = torch.compile(fn, backend=backend, fullgraph=True)(*args)
    return codes, out


def _runner(lm):
    return types.SimpleNamespace(
        model=lm,
        device=torch.device("cpu"),
        max_num_tokens=ROWS,
        model_config=types.SimpleNamespace(dtype=torch.float32),
    )


def _inputs(n=5):
    return torch.arange(n) % 32, torch.arange(n)


def test_off_installs_nothing(monkeypatch, stubs):
    from vllm.model_executor.models import deepseek_v2 as dsv2

    monkeypatch.setenv("TPU_MK_CAPTURE", "0")
    assert envs.TPU_MK_CAPTURE is False
    lm = _Lm()
    before = dsv2.DeepseekV2DecoderLayer.forward
    code_before, out_before = _graph_code(lm, *_inputs())
    assert mk_capture.install(_runner(lm)) is None
    assert dsv2.DeepseekV2DecoderLayer.forward is before
    assert not any(
        k.startswith(mk_capture.ATTR_PREFIX) for m in lm.modules() for k in vars(m)
    )
    code_after, out_after = _graph_code(lm, *_inputs())
    assert code_after == code_before
    torch.testing.assert_close(out_after, out_before, rtol=0, atol=0)


def test_wrappers_trace_to_nothing_without_buffers(monkeypatch, stubs):
    """The MTP draft's layers go through the same wrapped forwards with no
    buffers: their program must be today's."""
    lm = _Lm()
    code_plain, out_plain = _graph_code(lm, *_inputs())
    mk_capture._patch_classes()
    code_wrapped, out_wrapped = _graph_code(lm, *_inputs())
    assert code_wrapped == code_plain
    torch.testing.assert_close(out_wrapped, out_plain, rtol=0, atol=0)


def _reference(lm, ids, positions):
    """Each tap's expected value from an eager walk of the same layers."""
    from vllm_torchtpu.layers.adapter import moe_tp_decode

    exp = {}
    h, r = lm.model.embed_tokens(ids), None
    layers = lm.model.layers
    for i, layer in enumerate(layers):
        t = f"L{i:02d}"
        exp[f"{t}/h_in"] = h
        if r is not None:
            exp[f"{t}/r_in"] = r
            x, r = layer.input_layernorm(h, r)
        else:
            r, x = h, layer.input_layernorm(h)
        mla = layer.self_attn.mla_attn
        if mla.indexer is not None:
            exp[f"{t}/sel"] = torch.argsort(x, dim=-1, descending=True)[:, :SEL].to(
                torch.int32
            )
        a = mla.proj(x)[0]
        exp[f"{t}/attn"] = a
        x, r = layer.post_attention_layernorm(a, r)
        exp[f"{t}/mlp_in"] = x
        if isinstance(getattr(layer.mlp, "experts", None), _Experts):
            logits = layer.mlp.experts.gate(x)[0].float()
            exp[f"{t}/router_logits"] = logits
            h = moe_tp_decode.moe_tp_decode_forward(None, layer.mlp.experts, x, logits)
        else:
            h = layer.mlp.down_proj(layer.mlp.act_fn(layer.mlp.gate_up_proj(x)[0]))[0]
        if i == len(layers) - 1:
            exp[f"{t}/h_out"], exp[f"{t}/r_out"] = h, r
    return exp


def test_on_writes_every_tap(monkeypatch, stubs):
    monkeypatch.setenv("TPU_MK_CAPTURE", "1")
    lm = _Lm()
    ids, positions = _inputs(5)
    with torch.no_grad():
        expected = _reference(lm, ids, positions)
        plain = lm(ids, positions)
        state = mk_capture.install(_runner(lm))
        assert state is not None
        names = {s.name for s in state.specs}
        # Layer 0 has no residual in; topk ids/weights exist only for the
        # unarmed routing path, which this model does not take.
        assert {k for k in expected} <= names
        assert "L00/r_in" not in names and "L01/sel" not in names
        for s in state.specs:
            buf = getattr(s.module, mk_capture.ATTR_PREFIX + s.key)
            assert tuple(buf.shape) == (ROWS, s.width) and buf.dtype == s.dtype
        torch._dynamo.reset()
        out = torch.compile(lm, backend="aot_eager", fullgraph=True)(ids, positions)
        torch.testing.assert_close(out, plain, rtol=1e-5, atol=1e-6)
        taps = mk_capture.read_taps(state.specs, ids.shape[0])
    for name, want in expected.items():
        got = taps[name]
        assert tuple(got.shape) == (
            ids.shape[0],
            want.reshape(ids.shape[0], -1).shape[1],
        ), name
        tol = {} if got.is_floating_point() else {"rtol": 0, "atol": 0}
        torch.testing.assert_close(
            got,
            want.reshape(got.shape).to(got.dtype),
            msg=name,
            **({"rtol": 1e-5, "atol": 1e-6} | tol),
        )
    for name in ("L01/topk_ids", "L02/topk_weights"):
        assert not taps[name].any()
    mk_capture.detach_taps(state.specs)


def test_flatten_keeps_tensors_and_structure():
    @dataclasses.dataclass
    class Md:
        seq_lens: torch.Tensor
        block_tables: torch.Tensor
        kind: str = "all"

    tensors = {}
    skel = mk_capture.flatten(
        {"a": Md(torch.arange(3), torch.ones(2, 4, dtype=torch.int32))}, "md", tensors
    )
    assert skel["a"]["type"].endswith("Md") and skel["a"]["kind"] == "all"
    assert skel["a"]["seq_lens"] == {"tensor": "md/a/seq_lens"}
    assert set(tensors) == {"md/a/seq_lens", "md/a/block_tables"}
    data = mk_capture._safetensors_bytes(tensors)
    from safetensors.torch import load

    back = load(data)
    torch.testing.assert_close(back["md/a/block_tables"], tensors["md/a/block_tables"])
