# SPDX-License-Identifier: Apache-2.0
"""TPU_MINIMAX_M3_MSA_INDEX_SPLIT_LOCAL_Q (`local_index_q`): every rank computes
all lanes' index queries.

- (interpret) qk_norm_rope with extra index heads: the first five outputs are the
  plain kernel's bits; extra head e equals the plain kernel's index_q when that
  head sits in the index_q slot (its owner's computation), at whole and partial
  token blocks, head-major and token-major, rotate_q on and off. Negative
  control: a one-ulp change in one extra head's input is caught.
- `lane_heads` puts this rank's head and the others' in lane order for every
  lane (negative control: a swapped extra order is caught); `ext_columns` takes
  the other lanes' columns (member 0's) in `other_lanes` order.
- The split scoring's index queries: `lane_heads` of the per-rank kernel outputs
  equals the exchange's [T, lanes, D] (the owner's head per lane) for every rank
  of a TP8 / DCP2 layout.
- The flag refuses layouts without one KV head per DCP group and the env
  combinations that pass qkv without its rows (fused residual AR, Kernel A qkvn);
  the MK backbone is allowed (qkv_proj's own weight is unchanged).
"""

import numpy as np
import pytest
import torch

D, NQ = 128, 8  # per-rank layout at c32: 8 q heads, 1 k, 1 v, 1 index_q, 1 index_k


def _bits(x):
    return np.asarray(x).view(np.uint16)


def _rank_qkv(rng, tokens, lane_heads):
    """Per-rank qkv rows: shared q/k/v/ik columns, rank-specific index_q."""
    import jax.numpy as jnp

    base = rng.standard_normal((tokens, (NQ + 4) * D)).astype(np.float32) * 2
    return base, [jnp.asarray(h, jnp.bfloat16) for h in lane_heads]


@pytest.mark.parametrize(
    "tokens,block,head_major,rotate",
    [
        (24, 256, True, False),
        (32, 256, True, True),
        (200, 256, True, False),
        (1040, 256, True, False),
        (40, 256, False, False),
        (1040, 1024, True, True),
    ],
)
def test_extra_heads_bitwise(tokens, block, head_major, rotate):
    import jax.numpy as jnp

    from vllm_torchtpu.models.minimax_m3.kernels import qk_norm_rope as k

    rng = np.random.default_rng(tokens)
    qkv = rng.standard_normal((tokens, (NQ + 4) * D)).astype(np.float32) * 2
    extra = rng.standard_normal((tokens, 3 * D)).astype(np.float32) * 3
    cs = jnp.asarray(rng.uniform(-1, 1, (tokens, 64)), jnp.bfloat16)
    w = jnp.asarray(rng.uniform(0.5, 1.5, (NQ + 3, D)), jnp.float32)
    kw = dict(
        num_heads=NQ,
        num_kv_heads=1,
        head_dim=D,
        eps=1e-6,
        q_head_major=head_major,
        rotate_q=rotate,
        block_tokens=block,
        interpret=True,
    )
    xin = jnp.asarray(extra, jnp.bfloat16)
    out = k.qk_norm_rope(jnp.asarray(qkv, jnp.bfloat16), cs, w, extra=xin, **kw)
    ref = k.qk_norm_rope(jnp.asarray(qkv, jnp.bfloat16), cs, w, **kw)
    assert len(out) == 6 and out[5].shape == (tokens, 3 * D)
    for a, b in zip(out[:5], ref):
        np.testing.assert_array_equal(_bits(a), _bits(b))
    iq = (NQ + 2) * D
    for e in range(3):
        own = qkv.copy()
        own[:, iq : iq + D] = extra[:, e * D : (e + 1) * D]
        o = k.qk_norm_rope(jnp.asarray(own, jnp.bfloat16), cs, w, **kw)
        np.testing.assert_array_equal(
            _bits(out[5][:, e * D : (e + 1) * D]), _bits(o[3])
        )
    # Negative control: one ulp in extra head 1's input.
    poisoned = np.asarray(xin).copy()
    u = poisoned.view(np.uint16)
    u[tokens // 2, D + 3] ^= 1
    bad = k.qk_norm_rope(
        jnp.asarray(qkv, jnp.bfloat16), cs, w, extra=jnp.asarray(poisoned), **kw
    )
    assert (_bits(bad[5][:, D : 2 * D]) != _bits(out[5][:, D : 2 * D])).any()


@pytest.mark.parametrize("lanes", [2, 4])
def test_lane_heads_order(lanes):
    from vllm_torchtpu.models.minimax_m3 import local_index_q as liq

    t = 5
    heads = torch.randn(lanes, t, D, dtype=torch.float32).to(torch.bfloat16)
    for lane in range(lanes):
        others = liq.other_lanes(lane, lanes)
        extra = torch.cat([heads[j] for j in others], dim=1)
        got = liq.lane_heads(heads[lane], extra, torch.tensor([lane]), lanes)
        assert got.shape == (t, lanes, D)
        assert torch.equal(
            got.view(torch.int16), heads.transpose(0, 1).contiguous().view(torch.int16)
        )
        if lanes > 2:  # negative control: the extra heads in the wrong order
            wrong = torch.cat([heads[j] for j in reversed(others)], dim=1)
            bad = liq.lane_heads(heads[lane], wrong, torch.tensor([lane]), lanes)
            assert not torch.equal(bad.view(torch.int16), got.view(torch.int16))


def test_ext_columns_other_lanes():
    from vllm_torchtpu.models.minimax_m3 import local_index_q as liq

    tp, dcp, k = 8, 2, 16
    lanes = tp // dcp
    gw = torch.arange(tp * k * D, dtype=torch.float32).view(tp, k, D)
    gs = torch.arange(tp * D, dtype=torch.float32).view(tp, D)
    for rank in range(tp):
        w2, s2 = liq.ext_columns(gw, gs, rank, lanes, dcp)
        assert w2.shape == (k, 3 * D) and s2.shape == (3 * D,)
        for i, j in enumerate(liq.other_lanes(rank // dcp, lanes)):
            assert torch.equal(w2[:, i * D : (i + 1) * D], gw[j * dcp])
            assert torch.equal(s2[i * D : (i + 1) * D], gs[j * dcp])
            assert j != rank // dcp


def test_split_layout_matches_exchange():
    """TP8 / DCP2: rank r = lane * 2 + member; the exchange gathers lane j's index head
    (owner rank 2j's) in lane
    order. Each rank's local [T, lanes, D] must be exactly that, from its own
    head + the appended others."""
    import jax.numpy as jnp

    from vllm_torchtpu.models.minimax_m3 import local_index_q as liq
    from vllm_torchtpu.models.minimax_m3.kernels import qk_norm_rope as k

    tp, dcp, t = 8, 2, 16
    lanes = tp // dcp
    rng = np.random.default_rng(1)
    shared = rng.standard_normal((t, (NQ + 4) * D)).astype(np.float32)
    head_in = rng.standard_normal((lanes, t, D)).astype(np.float32) * 2
    cs = jnp.asarray(rng.uniform(-1, 1, (t, 64)), jnp.bfloat16)
    w = jnp.asarray(rng.uniform(0.5, 1.5, (NQ + 3, D)), jnp.float32)
    kw = dict(
        num_heads=NQ,
        num_kv_heads=1,
        head_dim=D,
        eps=1e-6,
        q_head_major=True,
        interpret=True,
    )
    iq = (NQ + 2) * D

    def rank_qkv(rank):
        x = shared.copy()
        x[:, iq : iq + D] = head_in[rank // dcp]
        return x

    owner_iq = [
        np.asarray(
            k.qk_norm_rope(jnp.asarray(rank_qkv(2 * j), jnp.bfloat16), cs, w, **kw)[3]
        )
        for j in range(lanes)
    ]
    exchange = np.stack(owner_iq, axis=1)  # [T, lanes, D]
    for rank in range(tp):
        others = liq.other_lanes(rank // dcp, lanes)
        xin = np.concatenate([head_in[j] for j in others], axis=1)
        out = k.qk_norm_rope(
            jnp.asarray(rank_qkv(rank), jnp.bfloat16),
            cs,
            w,
            extra=jnp.asarray(xin, jnp.bfloat16),
            **kw,
        )
        got = liq.lane_heads(
            torch.from_numpy(np.asarray(out[3].astype(jnp.float32))).to(torch.bfloat16),
            torch.from_numpy(np.asarray(out[5].astype(jnp.float32))).to(torch.bfloat16),
            torch.tensor([rank // dcp]),
            lanes,
        )
        ref = torch.from_numpy(exchange.astype(np.float32)).to(torch.bfloat16)
        assert torch.equal(got.view(torch.int16), ref.view(torch.int16)), rank


def test_refusals(monkeypatch):
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.minimax_m3 import local_index_q as liq

    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_MK_BACKBONE", True, raising=False)
    assert not liq.refusals()
    for name, val in (("TPU_MINIMAX_M3_FUSED_RESIDUAL_AR", 1),):
        monkeypatch.setattr(envs, name, val, raising=False)
        assert liq.refusals(), name
        monkeypatch.setattr(envs, name, type(val)(0), raising=False)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS", 32, raising=False)
    monkeypatch.setattr(
        envs, "TPU_MINIMAX_M3_MEGA_MOE_OPTS", "gate_bf16+qkvn", raising=False
    )
    assert liq.refusals()
    monkeypatch.setattr(
        envs, "TPU_MINIMAX_M3_MEGA_MOE_OPTS", "gate_bf16", raising=False
    )
    assert not liq.refusals()


def test_mark_layouts(monkeypatch):
    from types import SimpleNamespace

    from vllm_torchtpu import envs
    from vllm_torchtpu.models.minimax_m3 import local_index_q as liq

    def attn(dcp=2, kvh=1, rep=2):
        return SimpleNamespace(
            dcp_size=dcp,
            num_kv_heads=kvh,
            kv_head_replicas=rep,
            head_dim=D,
            num_heads=NQ,
            qkv_proj=SimpleNamespace(),
        )

    a = attn()
    assert (
        liq.mark(a, True, 8) == 0 and liq.MARK_ATTR not in a.qkv_proj.__dict__
    )  # flag off
    monkeypatch.setattr(
        envs, "TPU_MINIMAX_M3_MSA_INDEX_SPLIT_LOCAL_Q", True, raising=False
    )
    assert liq.mark(attn(), True, 8) == 0  # split off
    monkeypatch.setattr(
        envs, "TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS", 224, raising=False
    )
    a = attn()
    assert liq.mark(a, True, 8) == 3
    assert a.qkv_proj.__dict__[liq.MARK_ATTR] == (4, 2, D, (NQ + 2) * D)
    with pytest.raises(NotImplementedError):
        liq.mark(attn(), False, 8)  # fp8 caches: no split scoring
    with pytest.raises(NotImplementedError):
        liq.mark(attn(rep=1), True, 8)  # the lanes are not the index heads


def test_ext_linear_takes_qkv_forms():
    """The companion carries qkv_proj's prefix, flipped marker and kernel plans
    (so quant picks qkv_proj's form at every bucket), not the flag's mark."""
    from torch import nn

    from vllm_torchtpu.models.minimax_m3 import local_index_q as liq
    from vllm_torchtpu.models.minimax_m3 import quant

    qkv = nn.Module()
    qkv.prefix = "model.layers.3.self_attn.qkv_proj"
    qkv.__dict__[quant._PLAN_ATTR] = "16-96"
    qkv.__dict__[quant._WIDEN_ATTR] = ("128-224", 128, 224)
    qkv.__dict__["_tpu_weight_flipped"] = True
    qkv.__dict__[liq.MARK_ATTR] = (4, 2, D, 10 * D)
    ext = liq.ExtLinear(qkv, torch.zeros(16, 4 * D), torch.ones(4 * D), 3)
    assert ext.prefix == qkv.prefix
    assert ext.__dict__[quant._PLAN_ATTR] == "16-96"
    assert ext.__dict__[quant._WIDEN_ATTR] == ("128-224", 128, 224)
    assert ext.__dict__["_tpu_weight_flipped"] is True
    assert liq.MARK_ATTR not in ext.__dict__
    assert quant._kernel_plan(ext) == quant._kernel_plan(qkv)
    qkv.add_module(liq.EXT, ext)
    assert liq.ext_linear(qkv) is ext
    names = [n for n, _ in qkv.named_parameters()]
    assert names == ["iq_ext.weight", "iq_ext.weight_scale"]


def test_pad_tiles_applies_touch(monkeypatch):
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.minimax_m3 import local_index_q as liq

    w = torch.randn(16, 3 * D).to(torch.float8_e4m3fn)
    s = torch.full((3 * D,), 0.25, dtype=torch.bfloat16)
    pw, ps = liq.pad_tiles(w, s)
    assert pw.shape == (16, 4 * D) and ps.shape == (4 * D,)
    assert torch.equal(pw[:, : 3 * D].view(torch.uint8), w.view(torch.uint8))
    assert not pw[:, 3 * D :].float().any() and bool((ps[3 * D :] == 1).all())
    w2, s2 = liq.pad_tiles(pw, ps)  # already whole tiles: unchanged
    assert w2 is pw and s2 is ps
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS", 96, raising=False)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_FP8_SPLIT_MIN_ROWS", 0, raising=False)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_FP8_W8A8_MAX_ROWS", 0, raising=False)
    rows = lambda t: torch.zeros(t, 8, dtype=torch.bfloat16)  # noqa: E731
    assert liq.applies(rows(8)) and liq.applies(rows(96))
    assert not liq.applies(rows(128))  # the bf16 widen form
    assert not liq.applies(rows(8).float())
    assert not liq.applies((rows(8), torch.ones(8, 1)))  # e4m3 rows (SP)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_FP8_W8A8_MAX_ROWS", 16, raising=False)
    assert not liq.applies(rows(8)) and liq.applies(rows(32))
    from types import SimpleNamespace

    t = liq.touch(SimpleNamespace(weight=pw, weight_scale=ps))
    assert t.dtype == torch.int32 and t.shape == (1,) and int(t) == 0
