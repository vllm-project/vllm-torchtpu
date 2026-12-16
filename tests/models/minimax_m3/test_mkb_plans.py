"""TPU_MINIMAX_M3_MK_BACKBONE_PLANS (the MKB plan table): spec parsing, windows, overlap / coverage refusals (env and
bucket level), plan_scope, LOCAL_Q x Kernel A qkvn range awareness, the anchor list over two plans."""
import pytest
import torch

from vllm_torchtpu.models.minimax_m3 import local_index_q
from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb

PADS = (4, 8, 16, 24, 32, 40, 48, 64, 80, 96, 128, 256, 384, 512, 1024)


def test_plan_specs_parse():
    assert mb.plan_specs("") == ()
    assert mb.plan_specs("full@8-8") == (mb.PlanSpec("full", 8, 8),)
    assert mb.plan_specs("full@8") == (mb.PlanSpec("full", 8, 8),)
    assert mb.plan_specs("full@24-24+full@1-8") == (mb.PlanSpec("full", 1, 8), mb.PlanSpec("full", 24, 24))
    assert mb.PlanSpec("full", 1, 8).tag == "full1_8_"
    for bad in ("full:8", "full@8-4", "ws@8", "full@0-8", "full@x"):
        with pytest.raises(ValueError):
            mb.plan_specs(bad)


def test_plan_spec_refusals():
    specs = mb.plan_specs("full@1-8,full@24-24")
    assert not mb.plan_spec_refusals(specs, main_mode="ws", min_tokens=16, max_tokens=32, skip={24})
    # T24 not skipped by the main plan: overlap
    assert mb.plan_spec_refusals(specs, main_mode="ws", min_tokens=16, max_tokens=32, skip=set())
    # overlapping extra plans
    assert mb.plan_spec_refusals(mb.plan_specs("full@1-8,full@8-16"), main_mode="ws", min_tokens=32, max_tokens=96,
                                 skip=set())
    # main MIN reaches into the extra range
    assert mb.plan_spec_refusals(mb.plan_specs("full@8-8"), main_mode="ws", min_tokens=0, max_tokens=32, skip=set())


def test_plan_window_halfway():
    assert mb.plan_window(8, 8, PADS) == (6, 12)
    assert mb.plan_window(1, 8, PADS) == (2, 12)  # outer buckets 4 / 8; nothing below 4: 4 - 8 clamped to 0
    assert mb.plan_window(24, 24, PADS) == (20, 28)
    assert mb.plan_buckets(1, 8, PADS) == (4, 8)
    assert mb.plan_buckets(8, 24, PADS) == (8, 16, 24)
    assert mb.plan_buckets(9, 15, PADS) == ()
    for lo, hi in ((1, 8), (8, 8), (24, 24), (8, 24), (40, 48)):
        a, b = mb.plan_window(lo, hi, PADS)
        assert a not in PADS and b not in PADS, (lo, hi, a, b)  # bounds are never buckets (no pin at a hint)


def _table(monkeypatch, mn, mx, skip, extras, mode="ws"):
    monkeypatch.setattr(mb, "MIN_TOKENS", mn)
    monkeypatch.setattr(mb, "MAX_TOKENS", mx)
    monkeypatch.setattr(mb, "SKIP_TOKENS", mb.skip_tokens(skip))
    main = mb.Plan(first=4, sites=[], mesh=None, axis="x", n=8, mode=mode, stack=(), attn_kind="c32split")
    return [main] + [mb.Plan(first=3, sites=[], mesh=None, axis="x", n=8, mode="full", stack=(),
                             spec=mb.PlanSpec("full", lo, hi)) for lo, hi in extras]


def test_plan_bucket_refusals(monkeypatch):
    assert not mb.plan_bucket_refusals(_table(monkeypatch, 16, 32, "24", [(1, 8), (24, 24)]), PADS)
    # an extra window holding no bucket
    bad = mb.plan_bucket_refusals(_table(monkeypatch, 16, 32, "24", [(9, 12)]), PADS)
    assert any("no compile bucket" in b for b in bad)
    # an extra plan on a main-plan bucket
    bad = mb.plan_bucket_refusals(_table(monkeypatch, 16, 32, "", [(24, 24)]), PADS)
    assert any("main plan" in b for b in bad)
    assert mb.main_buckets(PADS) == (16, 24, 32)


class _M:
    pass


def test_plan_range_and_plans_of(monkeypatch):
    plans = _table(monkeypatch, 16, 32, "24", [(8, 8)])
    m = _M()
    assert mb.plans_of(m) == ()
    m.__dict__[mb.PLAN_ATTR] = plans[0]
    assert mb.plans_of(m) == (plans[0],)
    m.__dict__[mb.PLANS_ATTR] = tuple(plans)
    assert mb.plans_of(m) == tuple(plans)
    assert mb.plan_range(plans[0]) == (16, 32, frozenset({24}))
    assert mb.plan_range(plans[1]) == (8, 8, frozenset())
    monkeypatch.setitem(mb.PADDINGS, "p", PADS)
    assert mb.pick(m, 8) is plans[1] and mb.pick(m, 16) is plans[0] and mb.pick(m, 24) is None
    assert mb.pick(m, 4) is None and mb.pick(m, 40) is None
    assert "full@8-8 T [8]" in mb.plan_table(m)


def test_plan_scope_restores(monkeypatch):
    monkeypatch.setattr(mb, "MIN_TOKENS", 16)
    monkeypatch.setattr(mb, "MAX_TOKENS", 32)
    monkeypatch.setattr(mb, "SKIP_TOKENS", frozenset({24}))
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_BACKBONE_MODE", "ws")
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_BACKBONE_ATTN_KIND", "c32split")
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_BACKBONE_SKIP_TOKENS", "24")
    spec = mb.PlanSpec("full", 1, 8)
    with mb.plan_scope(spec):
        assert mb.mode() == "full" and mb.attn_kind() == "c16"
        assert (mb.MIN_TOKENS, mb.MAX_TOKENS, mb.SKIP_TOKENS) == (1, 8, frozenset())
        assert mb.pad_tokens() == 16 and mb.skip_tokens() == frozenset()
        assert mb._SCOPE["spec"] is spec
        traced = mb._token_scoped(lambda: (mb.MAX_TOKENS, mb.pad_tokens()), spec)
    assert mb.mode() == "ws" and mb.attn_kind() == "c32split"
    assert (mb.MIN_TOKENS, mb.MAX_TOKENS, mb.SKIP_TOKENS) == (16, 32, frozenset({24}))
    assert mb._SCOPE["spec"] is None and mb.pad_tokens() == 32
    # an extra plan's op body / fake, traced later outside the scope, sees its own token globals
    assert traced() == (8, 16)
    assert mb.MAX_TOKENS == 32


# ------------------------------------------------------------------------------------------- env refusals
C16D2 = {
    "TPU_MINIMAX_M3_MK_BACKBONE": "1", "TPU_MINIMAX_M3_MK_BACKBONE_MODE": "ws",
    "TPU_MINIMAX_M3_MK_BACKBONE_ATTN_KIND": "c32split", "TPU_MINIMAX_M3_MK_BACKBONE_MIN_TOKENS": "16",
    "TPU_MINIMAX_M3_MK_BACKBONE_MAX_TOKENS": "32", "TPU_MINIMAX_M3_MK_BACKBONE_SKIP_TOKENS": "24",
    "TPU_MINIMAX_M3_MK_WS_BUCKETS": "16+32", "TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK": "1",
    "TPU_MINIMAX_M3_MK_BACKBONE_RESTACK": "1", "TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE": "1",
    "TPU_SHAPE_VARIANTS_STRICT_KEY": "1", "TPU_MINIMAX_M3_MK_BACKBONE_XLA_STACKS": "oproj+shared+qkv",
    "TPU_MOE_EXPERT_LAYOUT": "dual", "TPU_MINIMAX_M3_NORM_WEIGHT_HOIST": "1", "TPU_MINIMAX_M3_NORM_STACK": "1",
    "TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES": "589824", "TPU_MINIMAX_M3_SP_A2A_OPROJ": "gather",
    "TPU_MINIMAX_M3_MSA_INDEX_SPLIT_LOCAL_Q": "1", "TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MIN_TOKENS": "16",
    "TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS": "224", "VLLM_TPU_MOE_REDUNDANT_EXPERTS": "2",
    "TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS": "8", "TPU_MINIMAX_M3_MEGA_MOE_OPTS": "gate_bf16+norank+dsc+wdma+qkvn",
    "TPU_MOE_TP_DENSE_FP4_MAX_TOKENS": "24", "TPU_MOE_TP_DENSE_FP4_LAYERS": "3:26",
    "TPU_MINIMAX_M3_MK_BACKBONE_PLANS": "full@1-8",
    "TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV": "TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT=rows+mt+pk+rp+et+cs",
}


def test_env_c16_dual_ok():
    assert mb.env_refusals(C16D2) == []


@pytest.mark.parametrize("over,needle", [
    ({"TPU_MINIMAX_M3_MK_BACKBONE_PLANS": "full@1-16"}, "overlaps the main plan"),
    ({"TPU_MINIMAX_M3_MK_BACKBONE_PLANS": "full@1-8,full@8-8"}, "overlap"),
    ({"TPU_MINIMAX_M3_MK_BACKBONE_PLANS": "full@1-8,full@24-24"}, "does not cover T 24"),
    ({"TPU_MINIMAX_M3_MK_BACKBONE_PLANS": "ws@8"}, "mode 'ws'"),
    ({"TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS": "0"}, "MEGA_MOE_MAX_TOKENS > 0"),
    ({"TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS": "4"}, "does not cover T 8"),
    ({"TPU_MINIMAX_M3_MEGA_MOE_OPTS": "gate_bf16"}, "qkvn"),
    ({"TPU_MOE_TP_DENSE_FP4_MAX_TOKENS": "0"}, "TP-dense copy"),
    ({"VLLM_TPU_MOE_REDUNDANT_EXPERTS": "0"}, "replica moves"),
    # LOCAL_Q: qkvn at T <= 8 and the index split from T 1 (c16d's MIN 1): both at T 1..8
    ({"TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MIN_TOKENS": "1"}, "T 1..8 take both"),
    ({"TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MIN_TOKENS": "8"}, "T 8..8 take both"),
])
def test_env_c16_dual_refusals(over, needle):
    env = dict(C16D2, **over)
    bad = mb.env_refusals(env)
    assert any(needle in b for b in bad), bad


def test_env_trace_env_needs_full_plan():
    env = dict(C16D2, TPU_MINIMAX_M3_MK_BACKBONE_PLANS="")
    assert any("unset TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV" in b for b in mb.env_refusals(env))
    # and without TRACE_ENV and plans the c16d single-plan env refuses only the qkvn x LOCAL_Q overlap if MEGA set
    env.pop("TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV")
    assert mb.env_refusals(env) == []


def test_env_single_plan_local_q_unchanged():
    """The old behaviour where the ranges overlap: qkvn with MEGA_MOE_MAX_TOKENS 32 and the split from T 1."""
    env = dict(C16D2, TPU_MINIMAX_M3_MK_BACKBONE_PLANS="", TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV="",
               TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS="32", TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MIN_TOKENS="1")
    assert any("qkvn passes qkv without its rows" in b for b in mb.env_refusals(env))


# ------------------------------------------------------------------------------------- LOCAL_Q range aware
def test_qkvn_overlap():
    q = ["gate_bf16", "qkvn"]
    assert local_index_q.qkvn_overlap(8, q, 16, 224) is None
    assert local_index_q.qkvn_overlap(8, q, 1, 224) == (1, 8)
    assert local_index_q.qkvn_overlap(32, q, 16, 224) == (16, 32)
    assert local_index_q.qkvn_overlap(64, q, 16, 224) == (16, 48)  # Kernel A's 48-row cap
    assert local_index_q.qkvn_overlap(32, ["gate_bf16"], 1, 224) is None
    assert local_index_q.qkvn_overlap(0, q, 1, 224) is None
    assert local_index_q.qkvn_overlap(32, q, 1, 0) == (1, 32)  # split max unset: the old any-T refusal


def test_local_index_q_refusals(monkeypatch):
    from vllm_torchtpu import envs

    for k, v in dict(TPU_MINIMAX_M3_FUSED_RESIDUAL_AR=0, TPU_MINIMAX_M3_MEGA_MOE_OPTS="gate_bf16+qkvn",
                     TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS=8, TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MIN_TOKENS=16,
                     TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS=224).items():
        monkeypatch.setattr(envs, k, v, raising=False)
    assert local_index_q.refusals() == []
    assert not local_index_q.split_rows(8) and local_index_q.split_rows(16) and not local_index_q.split_rows(256)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MIN_TOKENS", 1, raising=False)
    assert any("qkvn" in r for r in local_index_q.refusals())
    assert local_index_q.split_rows(8)


# ------------------------------------------------------------------------------------- anchor over two plans
class _Cache:
    def __init__(self, n):
        self.kv_cache = torch.zeros(n)


class _Attn(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(2))
        self.kv_cache, self.index_cache, self.scale_cache = _Cache(3), _Cache(3), _Cache(3)


class _Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _Attn()
        self.register_buffer("b", torch.zeros(1))


def _site(i, ly):
    return mb.LayerSite(i, ly, "ka", 0, 0, ly, ())


def test_anchor_two_plans(monkeypatch):
    import vllm.distributed

    from vllm_torchtpu.distributed import pallas_all_reduce
    from vllm_torchtpu.layers.adapter import mkb_layout

    monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: type("G", (), {"ranks": [0]})())
    monkeypatch.setattr(pallas_all_reduce, "armed_rank", lambda ranks: None)
    monkeypatch.setattr(mkb_layout, "_STACKS", {})
    layers = [_Layer() for _ in range(6)]
    inner = torch.nn.Module()
    inner.layers = torch.nn.ModuleList(layers)
    main = mb.Plan(first=0, sites=[_site(i, layers[i]) for i in range(4, 6)], mesh=None, axis="x", n=8, mode="ws",
                   stack=())
    extra = mb.Plan(first=2, sites=[_site(i, layers[i]) for i in range(2, 6)], mesh=None, axis="x", n=8,
                    mode="full", stack=(), spec=mb.PlanSpec("full", 8, 8))
    inner.__dict__[mb.PLAN_ATTR] = main
    single = mb._anchor_operands(inner, main)
    inner.__dict__[mb.PLANS_ATTR] = (main, extra)
    both = mb._anchor_operands(inner, main)
    # the main plan's operands first, in the same order; then the extra plan's layers 2, 3 (4, 5 already seen)
    ids = lambda ts: [id(t) for t in ts]  # noqa: E731
    assert ids(both[:len(single)]) == ids(single)
    extra_only = [t for i in (2, 3) for t in (*layers[i].parameters(), *layers[i].buffers(),
                                              layers[i].self_attn.kv_cache.kv_cache,
                                              layers[i].self_attn.index_cache.kv_cache,
                                              layers[i].self_attn.scale_cache.kv_cache)]
    assert ids(both[len(single):]) == ids(extra_only)
    assert len({id(t) for t in both}) == len(both)
    # deterministic: the same list on every call
    assert [id(t) for t in mb._anchor_operands(inner, main)] == [id(t) for t in both]


def test_env_gate_parse_nested_trace_env():
    from vllm_torchtpu.kernels.experimental.mkb.tools import env_gate

    line = ("'EXTRA_SERVER_ENV=TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT=pair+ip,TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV="
            "TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT=rows+pk;TPU_MINIMAX_M3_INDEXER_BSL=,TPU_TOKEN_BUCKET_EXTRA=4,8,24,"
            "TPU_MINIMAX_M3_MK_BACKBONE_PLANS=full@1-8' XY=1")
    env = env_gate.parse_env(line)
    assert env["TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV"] == ("TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT=rows+pk;"
                                                          "TPU_MINIMAX_M3_INDEXER_BSL=")
    assert env["TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT"] == "pair+ip"  # the inner item stays inside
    assert "TPU_MINIMAX_M3_INDEXER_BSL" not in env
    assert env["TPU_TOKEN_BUCKET_EXTRA"] == "4,8,24"
    assert env["TPU_MINIMAX_M3_MK_BACKBONE_PLANS"] == "full@1-8" and env["XY"] == "1"
