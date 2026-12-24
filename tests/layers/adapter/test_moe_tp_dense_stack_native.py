# SPDX-License-Identifier: Apache-2.0
"""TPU_MOE_TP_DENSE_STACK_NATIVE: the TP-dense copy built straight into the mkb_layout ka_tw / ka_ts stacks.

- prepare + finalize with the flag on write every layer's packed copy into its row of ONE preallocated [L, ...] stack
  per kind, bit for bit the per-layer _tpd_w / _tpd_s buffers the flag-off build registers; the layers keep no
  tensor (no per-layer view either) and get the row; the stack is filled in place (same storage throughout) and
  never restacked.
- the raw TP slices stay on the host until their layer's finalize (flag off: moved to the device once complete).
- readers with the EP experts per layer take (stack, row): the TP-dense op ("ka" key, the row reaches tw / ts
  only), Kernel A's served operands, the MKB full plan (tw / ts stay stacked, l0 = the TP-dense row).
- mkb_layout.arm adopts the stacks (no restack_ka) and, under MODE=ws without dual, skips restack_ep; MODE=full
  still restacks the EP experts. arm_ws: the EP stand-in form needs the all-KA program.
- flag off: unchanged (buffers, no stacks, the old op keys).
"""

import importlib
import types

import pytest
import torch

jax = pytest.importorskip("jax")

from vllm_torchtpu.layers.adapter import mkb_layout  # noqa: E402
from vllm_torchtpu.layers.adapter import moe_redundant  # noqa: E402
from vllm_torchtpu.layers.adapter import moe_tp_dense  # noqa: E402

EP, E, H, I = 8, 4, 256, 8 * 128
I_S = I // EP
N_MOE = 6


@pytest.fixture
def tpd(monkeypatch):
    """moe_tp_dense re-read with the env the test sets (and the registries reset); restored afterwards."""

    def load(native: bool):
        monkeypatch.setenv("TPU_MOE_TP_DENSE_FP4_MAX_TOKENS", "24")
        monkeypatch.delenv("TPU_MOE_TP_DENSE_FP4_LAYERS", raising=False)
        monkeypatch.setenv("TPU_MOE_TP_DENSE_STACK_NATIVE", "1" if native else "0")
        mkb_layout.reset()
        mod = importlib.reload(moe_tp_dense)
        mod.reset_native()
        return mod

    yield load
    mkb_layout.reset()
    monkeypatch.undo()
    importlib.reload(moe_tp_dense).reset_native()


class _Routed(torch.nn.Module):
    def __init__(self, idx: int, device="cpu"):
        super().__init__()
        self.layer_name = f"model.layers.{idx}.block_sparse_moe.experts"
        self.global_num_experts = E
        self.w13_weight = torch.nn.Parameter(torch.zeros(1, dtype=torch.uint8, device=device), requires_grad=False)
        self.moe_config = types.SimpleNamespace(experts_per_token=2)


def _raw(seed: int) -> dict:
    """One layer's raw TP slices (checkpoint dtypes / shapes of _capture's buffers)."""
    g = torch.Generator().manual_seed(seed)
    return {
        "w13_weight": torch.randint(0, 255, (E, 2 * I_S, H // 2), generator=g, dtype=torch.uint8),
        "w13_weight_scale": torch.rand(E, 2 * I_S, H // 16, generator=g),
        "w13_weight_scale_2": torch.rand(E, 2, generator=g) + 0.5,
        "w2_weight": torch.randint(0, 255, (E, H, I_S // 2), generator=g, dtype=torch.uint8),
        "w2_weight_scale": torch.rand(E, H, I_S // 16, generator=g),
        "w2_weight_scale_2": torch.rand(E, generator=g) + 0.5,
    }


def _pack(w13, s13, w2, s2):
    """A deterministic, input-dependent stand-in of the packed records (the real pack is a TPU jax_op)."""
    w = torch.cat([w13.reshape(E, -1), w2.reshape(E, -1)], 1)
    s = torch.cat([s13.reshape(E, -1), s2.reshape(E, -1)], 1)
    return w, s


def _env(mod, monkeypatch):
    monkeypatch.setattr(moe_redundant, "_layer_ep", lambda layer: (True, EP, 0))
    monkeypatch.setattr(moe_redundant, "_model_tag", lambda: "backbone")
    monkeypatch.setattr(moe_redundant, "_widen_ep_weight_filter", lambda: None)
    monkeypatch.setattr(moe_redundant, "_dummy_weights", lambda: False)
    from vllm_torchtpu.layers.adapter import fused_moe

    monkeypatch.setattr(fused_moe, "requant_load_kmajor_fp4", lambda w, s, block: (w, s))
    monkeypatch.setattr(mod, "_pack_op", lambda: _pack)


def _build(mod, monkeypatch, n=N_MOE, seeds=None):
    """prepare (every layer, as create_weights), then the raw slices, then finalize (as the post-load loop)."""
    _env(mod, monkeypatch)
    layers = [_Routed(3 + i) for i in range(n)]
    for r in layers:
        mod.prepare(r, H, I)
    for i, r in enumerate(layers):
        st = r._tpd
        st["raw"].update(_raw(100 + i if seeds is None else seeds[i]))
        for name in moe_tp_dense._RAW:
            st["seen"][name] = set(range(2 * E if name.startswith("w13") else E))
    for r in layers:
        mod.finalize(r, torch.zeros(1, H // 128), "silu")
    return layers


def test_native_rows_bitwise_equal_per_layer_buffers(tpd, monkeypatch):
    ref = _build(tpd(False), monkeypatch)
    want = [(r._tpd_w.clone(), r._tpd_s.clone()) for r in ref]
    assert not mkb_layout.has("ka_tw")
    mod = tpd(True)
    layers = _build(mod, monkeypatch)
    tw, ts = mkb_layout.stack("ka_tw"), mkb_layout.stack("ka_ts")
    assert tw.shape == (N_MOE,) + tuple(want[0][0].shape) and ts.shape == (N_MOE,) + tuple(want[0][1].shape)
    assert tw.dtype == want[0][0].dtype and ts.dtype == torch.float32
    for r, (m, (w, s)) in enumerate(zip(layers, want)):
        assert torch.equal(tw[r], w) and torch.equal(ts[r], s), r
        assert not hasattr(m, "_tpd_w") and not hasattr(m, "_tpd_s"), "no per-layer tensor / view"
        assert not m._buffers and m.__dict__.get("_tpd") is None
        assert mkb_layout.ka_row(m) == r and mkb_layout.row(m, "ka_ts") == r
        assert mod.active(m) and m._tpd_fs == I_S
        ow, os_ = mod.operands(m)
        assert ow is tw and os_ is ts
        assert int(mkb_layout.layer_operand(m).item()) == r
    assert mkb_layout.is_native("ka_tw") and mkb_layout.native_complete("ka_tw") and mkb_layout.native_complete("ka_ts")
    assert mkb_layout.ka_native_refusals(layers) == []
    assert mod.native_layers() == layers
    assert mod._STATS["layers"] == N_MOE


def test_native_stack_filled_in_place_never_restacked(tpd, monkeypatch):
    mod = tpd(True)
    ptrs = []
    orig = mkb_layout.native_put

    def put(group, module, piece, r):
        orig(group, module, piece, r)
        ptrs.append((group, mkb_layout.stack(group).untyped_storage().data_ptr()))

    monkeypatch.setattr(mkb_layout, "native_put", put)
    monkeypatch.setattr(mkb_layout, "restack", lambda *a, **k: pytest.fail("restack called"))
    _build(mod, monkeypatch)
    for g in mkb_layout.KA_GROUPS:
        got = {p for gg, p in ptrs if gg == g}
        assert len(got) == 1, f"{g}: the stack moved ({len(got)} storages)"
        assert got == {mkb_layout.stack(g).untyped_storage().data_ptr()}
        assert len([1 for gg, _ in ptrs if gg == g]) == N_MOE


def test_native_put_refusals(tpd, monkeypatch):
    mkb_layout.reset()
    mkb_layout.native_alloc("ka_tw", 2, (3,), torch.uint8, torch.device("cpu"))
    m = torch.nn.Module()
    with pytest.raises(ValueError, match="stack rows are"):
        mkb_layout.native_put("ka_tw", m, torch.zeros(4, dtype=torch.uint8), 0)
    with pytest.raises(ValueError, match="outside"):
        mkb_layout.native_put("ka_tw", m, torch.zeros(3, dtype=torch.uint8), 2)
    mkb_layout.native_put("ka_tw", m, torch.ones(3, dtype=torch.uint8), 1)
    with pytest.raises(ValueError, match="twice"):
        mkb_layout.native_put("ka_tw", torch.nn.Module(), torch.zeros(3, dtype=torch.uint8), 1)
    assert not mkb_layout.native_complete("ka_tw")
    assert "1 of 2 rows" in " ".join(mkb_layout.ka_native_refusals([m]))


def test_raw_slices_stay_on_host_until_finalize(tpd, monkeypatch):
    """_capture moves a complete raw tensor to the parameter's device (flag off); stack-native keeps it on the host
    (a meta parameter stands in for the TPU one)."""
    for native, dev in ((False, "meta"), (True, "cpu")):
        mod = tpd(native)
        _env(mod, monkeypatch)
        r = _Routed(3)
        mod.prepare(r, H, I)
        param = torch.zeros(1, device="meta")
        lw = torch.ones((I, H // 2), dtype=torch.uint8)
        for e in range(E):
            for sid in ("w1", "w3"):
                mod._capture(r._tpd, "w13_weight", param, lw, sid, e)
        assert r._tpd["raw"]["w13_weight"].device.type == dev, native


def test_native_refusals(tpd, monkeypatch):
    from vllm_torchtpu import envs

    mod = tpd(True)
    _env(mod, monkeypatch)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_SHARED_IN_COMBINE", True, raising=False)
    with pytest.raises(NotImplementedError, match="SHARED_IN_COMBINE"):
        mod.prepare(_Routed(3), H, I)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_SHARED_IN_COMBINE", False, raising=False)
    from vllm_torchtpu.layers.adapter import moe_tp_only

    monkeypatch.setattr(moe_tp_only, "DUAL", True)
    with pytest.raises(NotImplementedError, match="TPU_MOE_EXPERT_LAYOUT"):
        mod.prepare(_Routed(3), H, I)


def test_flag_off_unchanged(tpd, monkeypatch):
    mod = tpd(False)
    assert not mod.STACK_NATIVE
    keys = []
    monkeypatch.setattr(mod, "get_op", lambda **kw: keys.append(kw))
    layers = _build(mod, monkeypatch)
    assert not mkb_layout._STACKS and not mod.native_layers()
    for m in layers:
        assert isinstance(m._buffers["_tpd_w"], torch.Tensor) and mkb_layout.ka_row(m) is None
        assert mod.operands(m) == (m._tpd_w, m._tpd_s)


# ------------------------------------------------------------------------------------------------- readers


def test_fused_moe_ka_op_takes_the_row(tpd, monkeypatch):
    calls = []

    def fake_get_op(**kw):
        calls.append(kw)
        return lambda *a: a

    for native in (False, True):
        mod = tpd(native)
        layers = _build(mod, monkeypatch, n=3)
        monkeypatch.setattr(mod, "get_op", fake_get_op)
        kw = dict(hidden_states=torch.zeros(2, H), w1="w1", w2="w2", w1_scale="s1", w2_scale="s2",
                  topk_weights="tw", topk_ids="ti", experts_start="es", topk=2, activation="silu")
        out = mod.fused_moe(layers[2], kw, torch.zeros(2, 2, dtype=torch.int64))
        assert calls[-1]["stacked"] == ("ka" if native else False)
        head = out[:-3]
        if native:
            assert head[9] is mkb_layout.stack("ka_tw") and head[10] is mkb_layout.stack("ka_ts")
            assert len(head) == 12 and int(head[11].item()) == 2
        else:
            assert len(head) == 11 and head[9] is layers[2]._tpd_w


def test_op_impl_ka_row_reaches_tp_dense_only(tpd, monkeypatch):
    mod = tpd(True)
    seen = {}
    monkeypatch.setattr(mod, "tp_dense_routed", lambda *a, layer=None, **k: seen.setdefault("tp", layer))
    import vllm_torchtpu.layers.core.fused_moe_gmm as fmg

    monkeypatch.setattr(fmg, "fused_moe_func", lambda *a, layer=None, **k: seen.setdefault("ep", layer))
    x = jax.numpy.zeros((8, H))
    mod._op_body_ka(x, *(None,) * 8, "tw", "ts", "row", 2, "silu", I_S)
    assert seen["tp"] == "row"
    seen.clear()
    mod._op_body_ka(jax.numpy.zeros((64, H)), *(None,) * 8, "tw", "ts", "row", 2, "silu", I_S)
    assert seen["ep"] is None  # the EP experts are per layer: no row
    seen.clear()
    mod._op_body_stacked(x, *(None,) * 8, "tw", "ts", "row", 2, "silu", I_S)
    assert seen["tp"] == "row"


def test_get_op_keys(tpd):
    mod = tpd(True)
    a = mod.get_op(topk=2, fs=I_S, activation="silu", stacked="ka")
    b = mod.get_op(topk=2, fs=I_S, activation="silu", stacked=True)
    c = mod.get_op(topk=2, fs=I_S, activation="silu")
    assert len({id(a), id(b), id(c)}) == 3
    assert mod.get_op(topk=2, fs=I_S, activation="silu", stacked="ka") is a
    assert set(mod._OPS) >= {(2, "silu", I_S, "ka_stacked"), (2, "silu", I_S, "stacked"), (2, "silu", I_S)}


def test_kernel_a_ep_operands_with_native_row(tpd, monkeypatch):
    from vllm_torchtpu.models.minimax_m3 import mega_moe

    mod = tpd(True)
    layers = _build(mod, monkeypatch, n=3)
    m = layers[1]
    P = lambda n: torch.nn.Parameter(torch.zeros(n), requires_grad=False)  # noqa: E731
    m.w13_weight, m.w2_weight, m.w13_weight_scale, m.w2_weight_scale = P(1), P(2), P(3), P(4)
    start = torch.zeros(())
    ops = mega_moe._ep_operands(m, start)
    assert ops[:5] == (m.w13_weight, m.w2_weight, m.w13_weight_scale, m.w2_weight_scale, start)
    assert len(ops) == 6 and int(ops[5].item()) == 1
    plain = _Routed(9)
    plain.w13_weight, plain.w2_weight, plain.w13_weight_scale, plain.w2_weight_scale = P(1), P(1), P(1), P(1)
    assert len(mega_moe._ep_operands(plain, start)) == 5  # no TP-dense row: the old per-layer form


def test_mkb_full_plan_keeps_native_tw_ts_stacked(tpd, monkeypatch):
    from vllm_torchtpu.kernels.experimental.mkb import layer as ly
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb

    plan = types.SimpleNamespace(mode="full")
    for native in (False, True):
        mod = tpd(native)
        layers = _build(mod, monkeypatch, n=2)
        site = types.SimpleNamespace(kind="ka", offsets=(), layer=types.SimpleNamespace(
            block_sparse_moe=types.SimpleNamespace(experts=types.SimpleNamespace(routed_experts=layers[1]))))
        moe, _, per, stk = mb._layer_names(plan, site)
        assert moe is None
        if native:  # EP per layer (no ep_w13 stack), tw / ts from the native stacks
            assert "tw" in stk and "ts" in stk and "tw" not in per
        else:  # RESTACK=0 form unchanged: tw / ts per layer
            assert per[-2:] == ly.STACKED and "tw" not in stk


def test_ws_ep_standin_refusals():
    from vllm_torchtpu.models.minimax_m3 import mkb_ws

    assert mkb_ws.ep_standin_refusals((4, 59), (8, 16), (8, 16), 4, 56) == []
    assert "WS_KA_LAYERS must be 4-59" in " ".join(mkb_ws.ep_standin_refusals((4, 25), (8, 16), (8, 16), 4, 56))
    assert "WS_KA_LAYERS must be 4-59" in " ".join(mkb_ws.ep_standin_refusals(None, (8, 16), (8, 16), 4, 56))
    assert "[32]" in " ".join(mkb_ws.ep_standin_refusals((4, 59), (8, 16), (8, 16, 32), 4, 56))


def test_ws_cfg_flag_off_equal():
    from vllm_torchtpu.models.minimax_m3 import mkb_ws

    kw = dict(t=8, axis="x", n=8, dcp=2, hq=8, d=128, topk=16, decode_rows=8, eps=1e-6, first=4, layers=8,
              rows0=(0, 1, 2, 3), sc_share=4, offs=(), aux_rows=(), ar=None)
    assert mkb_ws.WsCfg(**kw) == mkb_ws.WsCfg(**kw, ep_standin=False)
    assert mkb_ws.WsCfg(**kw) != mkb_ws.WsCfg(**kw, ep_standin=True)


# ------------------------------------------------------------------------------------------------- arm


class _Lin(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(4, 4), requires_grad=False)
        self.weight_scale = torch.nn.Parameter(torch.ones(4), requires_grad=False)


def _arm_model(routed):
    """MoE decoder stand-ins around `routed` (what mkb_layout.arm reads)."""
    out = []
    for r in routed:
        r.w13_weight = torch.nn.Parameter(torch.zeros(2, 3, dtype=torch.uint8), requires_grad=False)
        r.w2_weight = torch.nn.Parameter(torch.zeros(2, 3, dtype=torch.uint8), requires_grad=False)
        r.w13_weight_scale = torch.nn.Parameter(torch.zeros(2, 1), requires_grad=False)
        r.w2_weight_scale = torch.nn.Parameter(torch.zeros(2, 1), requires_grad=False)
        r._rx_moves = torch.zeros(2, dtype=torch.int32)
        moe = torch.nn.Module()
        moe.gate = _Lin()
        moe.e_score_correction_bias = torch.nn.Parameter(torch.zeros(4), requires_grad=False)
        moe.experts = torch.nn.Module()
        moe.experts.routed_experts = r
        ly = types.SimpleNamespace(block_sparse_moe=moe, is_moe_layer=True)
        out.append(ly)
    return out


@pytest.mark.parametrize("mode,want_ep", [("ws", False), ("full", True)])
def test_arm_adopts_native_ka_and_skips_ep_restack_under_ws(tpd, monkeypatch, mode, want_ep):
    from vllm_torchtpu import envs

    mod = tpd(True)
    layers = _build(mod, monkeypatch, n=3)
    decs = _arm_model(layers)
    tw = mkb_layout.stack("ka_tw")
    ptr = tw.untyped_storage().data_ptr()
    monkeypatch.setattr(mkb_layout, "_moe_decoder_layers", lambda model: decs)
    monkeypatch.setattr(mkb_layout, "_decoder_layers", lambda model: decs)
    monkeypatch.setattr(mkb_layout, "_ep_refusal", lambda routed: None)
    monkeypatch.setattr(mkb_layout, "_prebuild_ep_ops", lambda routed: None)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_MK_BACKBONE_MODE", mode, raising=False)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_MK_BACKBONE_XLA_STACKS", "", raising=False)
    restacked = []
    orig = mkb_layout.restack

    def spy(group, holders, **kw):
        restacked.append(group)
        return orig(group, holders, **kw)

    monkeypatch.setattr(mkb_layout, "restack", spy)
    mkb_layout.arm(object())
    assert not {"ka_tw", "ka_ts"} & set(restacked), "the native stacks were restacked"
    assert mkb_layout.stack("ka_tw") is tw and tw.untyped_storage().data_ptr() == ptr
    assert (set(mkb_layout.EP_GROUPS) <= set(restacked)) == want_ep
    if not want_ep:
        assert not set(mkb_layout.EP_GROUPS) & set(restacked)
        assert all(mkb_layout.ep_row(m) is None and mkb_layout.ka_row(m) == i for i, m in enumerate(layers))
    else:
        assert all(mkb_layout.ep_row(m) == mkb_layout.ka_row(m) == i for i, m in enumerate(layers))


def test_arm_refuses_incomplete_native_stack(tpd, monkeypatch):
    from vllm_torchtpu import envs

    mod = tpd(True)
    layers = _build(mod, monkeypatch, n=3)
    mkb_layout._STATS["groups"]["ka_ts"]["filled"].discard(2)
    decs = _arm_model(layers)
    monkeypatch.setattr(mkb_layout, "_moe_decoder_layers", lambda model: decs)
    monkeypatch.setattr(mkb_layout, "_ep_refusal", lambda routed: None)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_MK_BACKBONE_MODE", "ws", raising=False)
    with pytest.raises(RuntimeError, match="2 of 3 rows"):
        mkb_layout.arm(object())


@pytest.mark.parametrize("mega_max,buckets,unlinked", [(32, (8, 16), True), (8, (16, 24, 32), False),
                                                       (8, (8, 16), True), (4, (8, 16), False)])
def test_ws_unlinks_prev_layer_qkvn_only_when_kernel_a_runs_at_a_ws_bucket(monkeypatch, mega_max, buckets, unlinked):
    """The c4 hybrid keeps Kernel A up to T32 (full@24 plan, served T32): layer 3's qkvn into the program's first
    layer would fold its qkv on the T8 / T16 WS steps (model.forward asserts). arm_ws drops that one link then; a
    config whose WS buckets are all above MEGA_MOE_MAX_TOKENS (c16e: 8 vs 16+) keeps it."""
    from vllm_torchtpu.models.minimax_m3 import mega_moe
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb
    from vllm_torchtpu.models.minimax_m3 import mkb_ws

    built = []
    monkeypatch.setattr(mega_moe, "MAX_TOKENS", mega_max)
    monkeypatch.setattr(mega_moe, "_build_op", lambda mesh, n, statics, hier=None, qkvn=None: built.append(
        (statics, hier, qkvn)) or "plain_op")
    monkeypatch.setattr(mb, "ws_buckets", lambda: buckets)
    layers = [types.SimpleNamespace() for _ in range(6)]
    layers[3].__dict__.update({mega_moe.OP_ATTR: "qkvn_op", mega_moe.NEXT_ATTR: layers[4], "_mega_moe_statics": "st"})
    layers[2].__dict__.update({mega_moe.OP_ATTR: "qkvn_op2", mega_moe.NEXT_ATTR: layers[3], "_mega_moe_statics": "st"})
    assert mkb_ws.unlink_prev_qkvn(layers, 4, "mesh", 8) == unlinked
    assert (mega_moe.NEXT_ATTR not in layers[3].__dict__) == unlinked
    assert layers[3].__dict__[mega_moe.OP_ATTR] == ("plain_op" if unlinked else "qkvn_op")
    assert built == ([("st", None, None)] if unlinked else [])
    assert layers[2].__dict__[mega_moe.NEXT_ATTR] is layers[3]  # only the link into the program is dropped
