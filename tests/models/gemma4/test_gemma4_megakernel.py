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
"""CPU unit tests for the Gemma 4 FP8 decode megakernel plugin and config."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import pytest

from vllm_torchtpu.megakernel.adapter import plugin as plugin_mod
from vllm_torchtpu.megakernel.core.runtime.contract import (
    FEATURE_KV_OFFLOAD,
    FEATURE_KV_TRANSFER,
    FEATURE_PREFIX_CACHING,
    FEATURE_SPEC_DECODE,
    PAR_DP,
    PAR_TP,
    Bucket,
    Decline,
)
from vllm_torchtpu.megakernel.core.runtime.stats import BatchShape
from vllm_torchtpu.models.gemma4 import megakernel as g4_mk
from vllm_torchtpu.models.gemma4.megakernel.config import (
    LANE,
    ActMode,
    ARMode,
    Gemma4MKGeometry,
    KVLayout,
    KVPoolSpec,
    KVWriteMode,
    default_tile_config,
    estimate_smem_bytes,
    estimate_vmem_bytes,
    max_reqs_for_bucket,
    resolve_bt_g_plan,
)


def _fake_hf_config(**overrides: object) -> SimpleNamespace:
    layer_types = (["sliding_attention"] * 5 + ["full_attention"]) * 10
    tc = dict(
        model_type="gemma4_text",
        hidden_size=5376,
        intermediate_size=21504,
        num_attention_heads=32,
        num_key_value_heads=16,
        head_dim=256,
        sliding_window=1024,
        num_global_key_value_heads=4,
        global_head_dim=512,
        attention_k_eq_v=True,
        attention_bias=False,
        enable_moe_block=False,
        num_experts=None,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
        hidden_activation="gelu_pytorch_tanh",
        rms_norm_eps=1e-6,
        layer_types=layer_types,
        rope_parameters={
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {
                "rope_type": "proportional",
                "rope_theta": 1000000.0,
                "partial_rotary_factor": 0.25,
            },
        },
    )
    tc.update(overrides)
    return SimpleNamespace(model_type="gemma4", text_config=SimpleNamespace(**tc))


def test_spec_is_stdlib_only_and_registered() -> None:
    code = (
        "import sys, vllm_torchtpu.models.gemma4.megakernel as m; "
        "assert not ({'torch', 'jax', 'vllm'} & set(sys.modules)); "
        "assert m.SPEC.name == 'gemma4'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr
    assert plugin_mod.SHORTHANDS["gemma4"].module == (
        "vllm_torchtpu.models.gemma4.megakernel"
    )
    assert g4_mk.SPEC.tp_sizes == (2, 4, 8)
    assert g4_mk.SPEC.parallelism == frozenset({PAR_TP, PAR_DP})
    assert FEATURE_KV_TRANSFER in g4_mk.SPEC.features
    assert FEATURE_PREFIX_CACHING in g4_mk.SPEC.features
    assert FEATURE_KV_OFFLOAD in g4_mk.SPEC.features
    assert FEATURE_SPEC_DECODE in g4_mk.SPEC.features
    assert "mask_invalid_kv" in g4_mk.SPEC.top_level_options
    for opt in ("ar_mode", "fast_glb_attn", "split_kv_g", "attn_btile_g", "kv_nbuf_g"):
        assert opt in g4_mk.SPEC.top_level_options
    assert g4_mk.SPEC.requires["kv_cache_dtype"] == "fp8"


def test_geometry_from_hf_config_and_smalls_alignment() -> None:
    geom = Gemma4MKGeometry.from_hf_config(_fake_hf_config(), tp_size=2)
    assert geom.num_layers == 60
    assert geom.num_sliding_layers == 50
    assert geom.num_global_layers == 10
    assert geom.nh_tp == 16
    assert geom.nkv_s_tp == 8 and geom.nkv_g_tp == 2
    assert geom.qkv_s_n == 8192
    assert geom.qkv_g_active_n == 9216 and geom.qkv_g_stored_n == 10240
    assert geom.s_words_per_tok == 1024 and geom.g_words_per_tok == 512
    assert geom.rope_angles_sliding == 128 and geom.rope_angles_global == 64
    assert geom.sm_scale == 1.0
    lay = geom.smalls_layout
    for val in lay.__dict__.values():
        assert val % LANE == 0


def test_geometry_from_hf_config_per_layer_config() -> None:
    """Matches transformers 5.x heterogeneous config (guarded top-level attrs)."""
    base = _fake_hf_config().text_config
    plc = [
        SimpleNamespace(num_key_value_heads=16, head_dim=256)
        if t == "sliding_attention"
        else SimpleNamespace(num_key_value_heads=4, head_dim=512)
        for t in base.layer_types
    ]

    class _Guarded(SimpleNamespace):
        @property
        def num_key_value_heads(self) -> int:
            raise RuntimeError("ambiguous global per-layer attr")

        @property
        def head_dim(self) -> int:
            raise RuntimeError("ambiguous global per-layer attr")

    d = {
        k: v
        for k, v in base.__dict__.items()
        if k not in ("num_key_value_heads", "head_dim")
    }
    d["per_layer_config"] = plc
    cfg = SimpleNamespace(model_type="gemma4", text_config=_Guarded(**d))
    geom = Gemma4MKGeometry.from_hf_config(cfg, tp_size=2)
    assert geom.nkv_s_tp == 8 and geom.head_dim_sliding == 256
    assert geom.nkv_g_tp == 2 and geom.head_dim_global == 512


@pytest.mark.parametrize("global_table_scale", [1, 2])
def test_kv_pool_spec_agg_and_pd(global_table_scale: int) -> None:
    geom = Gemma4MKGeometry.gemma4_31b(tp_size=2)
    spec = KVPoolSpec(
        num_pools=10,
        num_blocks=128,
        page_size=256,
        words_per_row=1024,
        num_groups=6,
        max_pages_per_seq=10,
        layer_to_pool=tuple(i // 6 for i in range(60)),
        layer_to_group=tuple(i % 6 for i in range(60)),
        swa_table_scale=1,
        global_table_scale=global_table_scale,
    )
    spec.validate(geom)
    assert spec.s_toks_per_row(geom) == 1
    assert spec.g_toks_per_row(geom) == 2


@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128, 256])
def test_default_tile_config_divisibility(batch_size: int) -> None:
    geom = Gemma4MKGeometry.gemma4_31b(tp_size=2)
    tc = default_tile_config(geom, batch_size)
    assert tc.act_mode == ActMode.W8A8
    assert tc.kv_write_mode == KVWriteMode.FUSED_INPLACE
    assert geom.q_s % tc.qkv_s_tn == 0 and geom.kv_s % tc.qkv_s_tn == 0
    assert geom.q_g % tc.qkv_g_tn == 0 and geom.kv_g % tc.qkv_g_tn == 0
    assert geom.hidden_size % tc.o_s_tn == 0
    assert geom.hidden_size % tc.o_g_tn == 0
    assert geom.inter_tp % tc.gu_tn == 0
    assert geom.hidden_size % tc.dn_tn == 0


def test_adapter_declines_and_k_eq_v_guard() -> None:
    torch = pytest.importorskip("torch")
    from vllm_torchtpu.models.gemma4.megakernel import adapter

    view_moe = SimpleNamespace(
        hf_config=_fake_hf_config(enable_moe_block=True, num_experts=8),
        tp_size=2,
        model=SimpleNamespace(),
    )
    res = adapter.create(view_moe, {})  # type: ignore[arg-type]
    assert isinstance(res, Decline) and res.code == g4_mk.DECLINE_UNSUPPORTED_CONFIG

    view_ple = SimpleNamespace(
        hf_config=_fake_hf_config(hidden_size_per_layer_input=256),
        tp_size=2,
        model=SimpleNamespace(),
    )
    res = adapter.create(view_ple, {})  # type: ignore[arg-type]
    assert isinstance(res, Decline) and res.code == g4_mk.DECLINE_UNSUPPORTED_CONFIG

    w = torch.zeros((16, 12), dtype=torch.float8_e4m3fn)
    s = torch.ones((12,), dtype=torch.float32)
    adapter._verify_k_eq_v(w, s, q_dim=4, kv_dim=4, label="ok")
    s_bad = s.clone()
    s_bad[9] = 2.0
    with pytest.raises(ValueError, match="weight_scale slices differ"):
        adapter._verify_k_eq_v(w, s_bad, q_dim=4, kv_dim=4, label="bad_s")
    w_bad = w.view(torch.uint8).clone()
    w_bad[0, 8] = 1
    with pytest.raises(ValueError, match="weight slices differ"):
        adapter._verify_k_eq_v(
            w_bad.view(torch.float8_e4m3fn), s, q_dim=4, kv_dim=4, label="bad_w"
        )


def test_adapter_decide_routing() -> None:
    torch = pytest.importorskip("torch")
    from vllm_torchtpu.models.gemma4.megakernel.adapter import Gemma4MegakernelProgram

    geom = Gemma4MKGeometry.gemma4_31b(tp_size=2)
    prog = Gemma4MegakernelProgram(
        SimpleNamespace(),
        geom,
        SimpleNamespace(),
        {},  # type: ignore[arg-type]
    )
    prog._group_rep_layers = ["model.layers.0.self_attn.attn"]
    prog._bucket_list = [
        Bucket(1, 8, out_rows=16),
        Bucket(1, 16, out_rows=16),
        Bucket(1, 32, out_rows=32),
    ]
    ctx = SimpleNamespace(input_ids=torch.zeros((16,), dtype=torch.int32))
    fwd_ok = plugin_mod.ForwardView(
        {"model.layers.0.self_attn.attn": object()},
        None,
        {},
        16,
        lambda *_: BatchShape(True, 5, 1, "ok"),
    )
    dec = prog.decide(ctx, fwd_ok)
    assert dec is not None and dec.eligible and dec.bucket_t == 8

    fwd_pf = plugin_mod.ForwardView(
        {"model.layers.0.self_attn.attn": object()},
        None,
        {},
        16,
        lambda *_: BatchShape(True, 1, 16, "ok"),
    )
    dec_pf = prog.decide(ctx, fwd_pf)
    assert (
        dec_pf is not None and not dec_pf.eligible and dec_pf.reason == "stock_prefill"
    )


def test_adapter_buckets_extra_token_paddings() -> None:
    pytest.importorskip("torch")
    from vllm_torchtpu.models.gemma4.megakernel import adapter

    assert adapter._parse_buckets("8:16:32:96") == (8, 16, 32, 96)
    assert adapter._parse_buckets("16, 8, 64") == (8, 16, 64)

    geom = Gemma4MKGeometry.gemma4_31b(tp_size=2)
    view = SimpleNamespace(
        vllm_config=SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=224))
    )
    prog = adapter.Gemma4MegakernelProgram(
        view,
        geom,
        SimpleNamespace(),
        {},  # type: ignore[arg-type]
    )
    prog.pool_spec = KVPoolSpec(
        num_pools=10,
        num_blocks=128,
        page_size=256,
        words_per_row=1024,
        num_groups=6,
        max_pages_per_seq=10,
        layer_to_pool=tuple(i // 6 for i in range(60)),
        layer_to_group=tuple(i % 6 for i in range(60)),
    )
    bks = prog.buckets((16, 32, 64, 96, 128, 192, 224, 256, 512))
    assert [(b.B, b.out_rows) for b in bks] == [
        (8, 16),
        (16, 16),
        (32, 32),
        (64, 64),
        (96, 96),
        (128, 128),
        (192, 192),
        (224, 224),
    ]


def test_adapter_buckets_256k_smem_and_streaming() -> None:
    pytest.importorskip("torch")
    from vllm_torchtpu.models.gemma4.megakernel import adapter

    geom = Gemma4MKGeometry.gemma4_31b(tp_size=2)
    view = SimpleNamespace(
        vllm_config=SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=256))
    )
    prog = adapter.Gemma4MegakernelProgram(
        view,
        geom,
        SimpleNamespace(),
        {"mask_invalid_kv": "true"},  # type: ignore[arg-type]
    )
    assert prog._mask_invalid_kv is True
    for page_size, max_pages in ((256, 1024), (128, 2048)):
        ps = KVPoolSpec(
            num_pools=10,
            num_blocks=7127,
            page_size=page_size,
            words_per_row=1024,
            num_groups=6,
            max_pages_per_seq=max_pages,
            layer_to_pool=tuple(i // 6 for i in range(60)),
            layer_to_group=tuple(i % 6 for i in range(60)),
        )
        prog.pool_spec = ps
        bks = prog.buckets((16, 32, 64, 128, 256, 512))
        assert [b.B for b in bks] == [8, 16, 32, 64, 128, 256]
        for b in (8, 16, 32, 64, 128, 256):
            tc = default_tile_config(geom, b, page_size=page_size)
            assert estimate_smem_bytes(geom, ps, b, tc) <= 768 * 1024
    ps256 = KVPoolSpec(
        num_pools=10,
        num_blocks=7127,
        page_size=256,
        words_per_row=1024,
        num_groups=6,
        max_pages_per_seq=1024,
        layer_to_pool=tuple(i // 6 for i in range(60)),
        layer_to_group=tuple(i % 6 for i in range(60)),
    )
    assert resolve_bt_g_plan(geom, ps256, 64, default_tile_config(geom, 64))[0] is False
    st, mp_pad, nb, gg = resolve_bt_g_plan(
        geom, ps256, 256, default_tile_config(geom, 256)
    )
    assert (st, mp_pad, nb, gg) == (True, 1024, 4, (5,))


@pytest.mark.parametrize(
    ("tp", "wpr", "s_ppp", "g_ppp", "g_ts"),
    [(4, 512, 1, 2, 2), (4, 512, 1, 2, 1), (8, 256, 1, 1, 1)],
)
def test_hnd_pool_spec_and_tp48_tiles(
    tp: int, wpr: int, s_ppp: int, g_ppp: int, g_ts: int
) -> None:
    geom = Gemma4MKGeometry.gemma4_31b(tp_size=tp)
    assert geom.can_split_kv_g is (tp == 8)
    ps = KVPoolSpec(
        num_pools=10,
        num_blocks=8192,
        page_size=128,
        words_per_row=wpr,
        num_groups=6,
        max_pages_per_seq=2048,
        layer_to_pool=tuple(i // 6 for i in range(60)),
        layer_to_group=tuple(i % 6 for i in range(60)),
        global_table_scale=g_ts,
        layout=KVLayout.HND,
    )
    ps.validate(geom)
    assert ps.pool_shape == (8192, wpr, 4, 128)
    assert ps.s_toks_per_row(geom) == s_ppp
    assert ps.g_toks_per_row(geom) == g_ppp
    for b in (8, 16, 32, 64):
        tc = default_tile_config(
            geom, b, page_size=128, kv_layout=KVLayout.HND, split_kv_g=(tp == 8)
        )
        assert tc.ar_mode == (ARMode.HIER if (tp == 8 or b >= 32) else ARMode.DIRECT)
        assert tc.swa_tile_sz == 128 and tc.glb_tile_sz == 128
        assert tc.split_kv_g is (tp == 8)
        assert geom.inter_tp % tc.gu_tn == 0 and tc.gu_tn <= 1536
        assert estimate_smem_bytes(geom, ps, b, tc) <= 768 * 1024
        assert estimate_vmem_bytes(geom, ps, b, tc) <= 60 * 1024 * 1024


@pytest.mark.parametrize("t_val", [2, 3, 4, 5, 6, 7, 8])
def test_mtp_verify_buckets_and_routing(t_val: int) -> None:
    torch = pytest.importorskip("torch")
    from vllm_torchtpu.models.gemma4.megakernel import adapter

    assert max_reqs_for_bucket(8, t_val) == 8
    assert max_reqs_for_bucket(64, t_val) % 8 == 0
    assert max_reqs_for_bucket(64, t_val) >= 64 // t_val

    for tp, lay, p_sz, wpr, mp in (
        (2, KVLayout.NHD, 256, 1024, 1024),
        (4, KVLayout.HND, 128, 512, 2048),
        (8, KVLayout.HND, 128, 256, 2048),
    ):
        geom = Gemma4MKGeometry.gemma4_31b(tp_size=tp)
        ps = KVPoolSpec(
            num_pools=10,
            num_blocks=8192,
            page_size=p_sz,
            words_per_row=wpr,
            num_groups=6,
            max_pages_per_seq=mp,
            layer_to_pool=tuple(i // 6 for i in range(60)),
            layer_to_group=tuple(i % 6 for i in range(60)),
            layout=lay,
        )
        for b in (8, 16, 32, 64, 128, 256):
            tc = default_tile_config(
                geom,
                b,
                page_size=p_sz,
                kv_layout=lay,
                split_kv_g=(tp == 8),
                tokens_per_req=t_val,
            )
            assert estimate_smem_bytes(geom, ps, b, tc) <= 768 * 1024
            assert estimate_vmem_bytes(geom, ps, b, tc) <= 60 * 1024 * 1024

    geom8 = Gemma4MKGeometry.gemma4_31b(tp_size=8)
    runner = SimpleNamespace(
        _attn_metadata_builder_ctx=SimpleNamespace(num_reqs=2),
        query_start_loc_np=[0, t_val, 2 * t_val],
    )
    view = SimpleNamespace(
        _runner=runner,
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=64),
            speculative_config=SimpleNamespace(num_speculative_tokens=t_val - 1),
        ),
    )
    prog = adapter.Gemma4MegakernelProgram(
        view,
        geom8,
        SimpleNamespace(),
        {"split_kv_g": True},  # type: ignore[arg-type]
    )
    prog.pool_spec = KVPoolSpec(
        num_pools=10,
        num_blocks=8192,
        page_size=128,
        words_per_row=256,
        num_groups=6,
        max_pages_per_seq=2048,
        layer_to_pool=tuple(i // 6 for i in range(60)),
        layer_to_group=tuple(i % 6 for i in range(60)),
        layout=KVLayout.HND,
    )
    prog._group_rep_layers = ["model.layers.0.self_attn.attn"]
    bks = prog.buckets((16, 32, 64, 128, 256, 512))
    assert (1, 8) in {(bk.T, bk.B) for bk in bks}
    assert (t_val, 8) in {(bk.T, bk.B) for bk in bks}
    assert (t_val, 16) in {(bk.T, bk.B) for bk in bks}
    assert (t_val, 128) in {(bk.T, bk.B) for bk in bks}

    ctx = SimpleNamespace(input_ids=torch.zeros((16,), dtype=torch.int32))
    # Simulate inspect_batch_shape returning stock_prefill on non-Mamba T>1.
    fwd = plugin_mod.ForwardView(
        {"model.layers.0.self_attn.attn": object()},
        None,
        {},
        16,
        lambda *_: BatchShape(False, 2, 0, "stock_prefill"),
    )
    dec = prog.decide(ctx, fwd)
    exp_b = 8 if 2 * t_val <= 8 else 16
    assert dec is not None and dec.eligible
    assert (dec.tokens_per_seq, dec.bucket_t) == (t_val, exp_b)
    assert dec.reason == f"mk_t{t_val}_b{exp_b}"

    # Non-uniform batch (1 decode + 1 verify) falls back to stock_mixed.
    runner.query_start_loc_np = [0, 1, 1 + t_val]
    dec_mix = prog.decide(ctx, fwd)
    assert dec_mix is not None and not dec_mix.eligible
    assert dec_mix.reason == "stock_mixed"


def test_adapter_declines_excess_spec_tokens() -> None:
    pytest.importorskip("torch")
    from vllm_torchtpu.models.gemma4.megakernel import adapter

    view = SimpleNamespace(
        hf_config=_fake_hf_config(),
        tp_size=2,
        model=SimpleNamespace(),
        vllm_config=SimpleNamespace(
            speculative_config=SimpleNamespace(num_speculative_tokens=8)
        ),
    )
    res = adapter.create(view, {})  # type: ignore[arg-type]
    assert isinstance(res, Decline) and res.code == g4_mk.DECLINE_UNSUPPORTED_CONFIG
