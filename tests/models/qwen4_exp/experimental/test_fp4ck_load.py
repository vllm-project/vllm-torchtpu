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
"""FP4 checkpoint loading (fp4ck_load) and the per-channel FP4 helpers (fp4pc), on CPU."""

import types

import pytest
import torch

from vllm_torchtpu.models.qwen4_exp.experimental import fp4ck_load, fp4pc


def _ckpt_pair(n: int, k: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A checkpoint pair as tools/fp4ckpt writes it: every row holds a +-6 code."""
    g = torch.Generator().manual_seed(seed)
    c = torch.randint(0, 16, (n, k), generator=g, dtype=torch.uint8)
    c[:, 0] = 7 + 8 * (torch.arange(n) % 2).to(torch.uint8)  # a +-6 code in every row
    q = c[:, 0::2] + c[:, 1::2] * 16
    s = torch.rand(n, generator=g) * 1e-2 + 1e-4
    return q, s


def test_dense_round_trip_reproduces_codes():
    q, s = _ckpt_pair(96, 256, 0)
    w = fp4pc.dequant_nk(q, s, torch.bfloat16)  # what the loader hands the model
    q2, s2 = fp4pc.quant_kn(w.t().contiguous(), native=False)  # a decode consumer, K-major
    assert torch.equal(fp4pc.unpack(q2).t(), fp4pc.unpack(q))
    assert torch.allclose(s2, s, rtol=2**-8, atol=0)


def _experts_module(e: int, inter: int, hidden: int):
    return types.SimpleNamespace(
        local_num_experts=e,
        w13_weight=torch.empty(e, 2 * inter, hidden),
        w2_weight=torch.empty(e, hidden, inter),
    )


def test_expert_chain_is_exact():
    e, inter, hidden = 3, 128, 256
    mod = _experts_module(e, inter, hidden)
    ckpt, stream = {}, []
    for x in range(e):
        for i, (proj, n, k) in enumerate(
            (("gate_proj", inter, hidden), ("up_proj", inter, hidden), ("down_proj", hidden, inter))
        ):
            q, s = _ckpt_pair(n, k, 10 * x + i)
            base = f"model.language_model.layers.0.mlp.experts.{x}.{proj}"
            ckpt[(x, proj)] = (q, s)
            stream += [(base + ".weight", q), (base + ".weight_scale", s)]
    stream.append(("model.language_model.layers.0.mlp.gate.weight", torch.zeros(4, 4)))
    got = dict(fp4ck_load.rewrite(stream, lambda base: (mod, int(base.split(".")[6]))))
    assert "model.language_model.layers.0.mlp.gate.weight" in got
    # Assemble what FusedMoE holds ([E, N, K] e4m3, unit block scales), then the
    # FP8 method's per-channel requantization (scale = amax / 448 over K).
    w13 = torch.stack(
        [torch.cat([got[f"model.language_model.layers.0.mlp.experts.{x}.{p}.weight"].float()
                    for p in ("gate_proj", "up_proj")]) for x in range(e)]
    )
    w2 = torch.stack(
        [got[f"model.language_model.layers.0.mlp.experts.{x}.down_proj.weight"].float() for x in range(e)]
    )
    for x in range(e):
        for p in ("gate_proj", "up_proj", "down_proj"):
            assert bool((got[f"model.language_model.layers.0.mlp.experts.{x}.{p}.weight_scale_inv"] == 1).all())
    packed = []
    for w in (w13, w2):
        kmaj = w.transpose(1, 2)  # [E, K, N]
        c = kmaj.abs().amax(dim=1, keepdim=True) / 448.0
        packed.append(((kmaj / c).to(torch.float8_e4m3fn), c[:, None]))  # scale [E,1,1,N]
    s13, s2 = fp4ck_load.apply_stashed_scale(mod, packed[0][1], packed[1][1], "float8_e4m3fn", None)
    assert not hasattr(mod, fp4ck_load.FP4CK_SCALE_ATTR)
    # FP4D arming (moe_decode._requantize_fp4 / expert_views.fp4mk_requant): absmax / 6.
    from vllm_torchtpu.megakernel.adapter.expert_views import fp4mk_requant

    for (w8, _), sc, name, projs in (
        (packed[0], s13, "w13", ("gate_proj", "up_proj")),
        (packed[1], s2, "w2", ("down_proj",)),
    ):
        q4, s4 = fp4mk_requant(w8, sc.reshape(e, -1))
        codes = fp4pc.unpack(q4)  # [E, K, N]
        for x in range(e):
            want_c = torch.cat([fp4pc.unpack(ckpt[(x, p)][0]) for p in projs])  # [N, K]
            want_s = torch.cat([ckpt[(x, p)][1] for p in projs])
            assert torch.equal(codes[x].t(), want_c), (name, x)
            assert torch.allclose(s4[x], want_s, rtol=1e-6, atol=0), (name, x)


def test_unpaired_tensor_raises():
    q, _ = _ckpt_pair(8, 16, 3)
    with pytest.raises(ValueError, match="unpaired"):
        list(fp4ck_load.rewrite(
            [("model.language_model.layers.3.linear_attn.out_proj.weight", q)], lambda base: None
        ))


def test_other_weight_scale_passes_through():
    """The FP8 PLE n-gram embedding carries its own `.weight_scale` (j-8e7330ba-7dbb-430b-add9)."""
    s = torch.ones(4)
    w = torch.zeros(4, 8, dtype=torch.uint8)
    base = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_3"
    out = list(fp4ck_load.rewrite([(base + ".weight", w), (base + ".weight_scale", s)], lambda b: None))
    assert [n for n, _ in out] == [base + ".weight", base + ".weight_scale"]


def test_remote_expert_dropped_and_scale_skip():
    q, s = _ckpt_pair(8, 16, 4)
    base = "model.language_model.layers.0.mlp.experts.9.up_proj"
    out = list(fp4ck_load.rewrite([(base + ".weight", q), (base + ".weight_scale", s)], lambda b: None))
    assert out == []
    assert fp4ck_load.is_remote_expert_channel_scale(base + ".weight_scale", {1, 2})
    assert not fp4ck_load.is_remote_expert_channel_scale(base + ".weight_scale", {9})
    assert not fp4ck_load.is_remote_expert_channel_scale("x.linear_attn.out_proj.weight_scale", {1})
