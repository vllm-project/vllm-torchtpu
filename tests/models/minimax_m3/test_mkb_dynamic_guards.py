"""The MKB step guards (applies' MIN..MAX + SKIP windows, MODE=ws bucket pick) under Dynamo with the token dim
marked dynamic, as vLLM traces the model: no trace may pin the dim ("Constraints violated", round-5 GSMs: c16
MIN 16 + skip 24 pinned T = 16; ws_ops[t] pinned T = 32)."""
import pytest
import torch

from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb

PADS = (1, 2, 4, 8, 16, 24, 32, 40, 48, 64, 80, 96, 128, 160, 192, 224, 256, 384, 512, 1024, 1536, 2048)


def _step(x, ws_buckets):
    n = x.shape[0]
    # another site's bucket bound on every step (msa_dcp_fused.eligible: T < 129): must not meet a window bound
    x = x + (100 if n < 129 else 200)
    lo, hi = mb.mkb_range_window()
    if not lo < n < hi:
        return x + 1
    if any(a < n < b for a, b in mb.skip_windows()):
        return x + 2
    k = 3
    for (a, b), bk in zip(mb.ws_windows(ws_buckets, PADS), ws_buckets):
        if a < n < b:
            k = 10 + bk
    return x + k


@pytest.mark.parametrize("mn,mx,skip,ws", [(16, 32, "24", (16, 32)), (32, 96, "", (32, 48, 64)),
                                           (32, 96, "", (32, 48, 64, 96)), (16, 64, "24", (16, 32, 48, 64)),
                                           (32, 112, "", (32, 48, 64, 96))])
def test_no_pinned_token_dim(monkeypatch, mn, mx, skip, ws):
    monkeypatch.setattr(mb, "MIN_TOKENS", mn)
    monkeypatch.setattr(mb, "MAX_TOKENS", mx)
    monkeypatch.setattr(mb, "SKIP_TOKENS", mb.skip_tokens(skip))
    monkeypatch.setitem(mb.PADDINGS, "p", PADS)
    for t in PADS[:14]:
        torch._dynamo.reset()
        f = torch.compile(lambda x: _step(x, ws), backend="eager", fullgraph=True)
        x = torch.zeros(t, 4)
        torch._dynamo.mark_dynamic(x, 0)
        out = f(x)  # raises ConstraintViolationError when a trace pins dim 0
        want = _step(x, ws)
        assert torch.equal(out, want), t


def test_old_min_test_pins(monkeypatch):
    """Negative control: the old MIN <= T test next to the skip window pins T = 16."""
    monkeypatch.setitem(mb.PADDINGS, "p", PADS)
    monkeypatch.setattr(mb, "SKIP_TOKENS", mb.skip_tokens("24"))

    def old(x):
        n = x.shape[0]
        if not 16 <= n <= 32 or any(a < n < b for a, b in mb.skip_windows()):
            return x + 1
        return x + 2

    torch._dynamo.reset()
    x = torch.zeros(16, 4)
    torch._dynamo.mark_dynamic(x, 0)
    with pytest.raises(Exception, match="Constraints violated|specialized"):
        torch.compile(old, backend="eager", fullgraph=True)(x)


# ---- TPU_MINIMAX_M3_MK_BACKBONE_PLANS: plan selection (mkb_backbone.pick) under the same dynamic trace
class _Model:
    """A module stand-in carrying the plan table the way arm() leaves it (PLAN_ATTR / PLANS_ATTR in __dict__)."""


def _plans(mode, extras):
    main = mb.Plan(first=4, sites=[], mesh=None, axis="x", n=8, mode=mode, stack=())
    out = [main]
    for lo, hi in extras:
        out.append(mb.Plan(first=3, sites=[], mesh=None, axis="x", n=8, mode="full", stack=(),
                           spec=mb.PlanSpec("full", lo, hi)))
    m = _Model()
    m.__dict__[mb.PLAN_ATTR] = main
    if extras:
        m.__dict__[mb.PLANS_ATTR] = tuple(out)
    return m, out


def _plan_step(x, model, plans, ws_buckets):
    n = x.shape[0]
    # other sites' bucket bounds on every step: msa_dcp_fused.eligible (T < 129) and Kernel A's gate on the served
    # layers (mega_moe.applies: 0 < T <= MEGA_MOE_MAX_TOKENS, here the extra plans' top)
    x = x + (100 if n < 129 else 200)
    x = x + (7 if 0 < n <= max(q.spec.hi for q in plans[1:]) else 0)
    p = mb.pick(model, n)
    if p is None:
        return x + 1
    k = 100 * plans.index(p) + 3
    if p is plans[0]:
        for (a, b), bk in zip(mb.ws_windows(ws_buckets, PADS), ws_buckets):
            if a < n < b:
                k += 10 + bk
    return x + k


# (MIN, MAX, SKIP, WS buckets, extra plan ranges): c16 dual (T8 / T4..8), c16 dual + T24, c32 low T
PLAN_CASES = [(16, 32, "24", (16, 32), ((8, 8),)), (16, 32, "24", (16, 32), ((1, 8),)),
              (16, 32, "24", (16, 32), ((8, 8), (24, 24))), (16, 32, "24", (16, 32), ((4, 8), (24, 24))),
              (32, 96, "", (32, 48, 64), ((8, 24),)), (32, 96, "", (32, 48, 64, 96), ((16, 16), (24, 24))),
              (16, 64, "24", (16, 32, 48, 64), ((1, 8), (24, 24)))]


@pytest.mark.parametrize("mn,mx,skip,ws,extras", PLAN_CASES)
def test_plan_pick_no_pinned_token_dim(monkeypatch, mn, mx, skip, ws, extras):
    monkeypatch.setattr(mb, "MIN_TOKENS", mn)
    monkeypatch.setattr(mb, "MAX_TOKENS", mx)
    monkeypatch.setattr(mb, "SKIP_TOKENS", mb.skip_tokens(skip))
    monkeypatch.setitem(mb.PADDINGS, "p", PADS)
    model, plans = _plans("ws", extras)
    for t in PADS[:14]:
        torch._dynamo.reset()
        f = torch.compile(lambda x: _plan_step(x, model, plans, ws), backend="eager", fullgraph=True)
        x = torch.zeros(t, 4)
        torch._dynamo.mark_dynamic(x, 0)
        out = f(x)  # raises ConstraintViolationError when a trace pins dim 0
        assert torch.equal(out, _plan_step(x, model, plans, ws)), t


@pytest.mark.parametrize("mn,mx,skip,ws,extras", PLAN_CASES)
def test_plan_pick_buckets(monkeypatch, mn, mx, skip, ws, extras):
    """Host side: each bucket goes to the main plan (its MKB buckets), the extra plan whose range holds it, or none."""
    monkeypatch.setattr(mb, "MIN_TOKENS", mn)
    monkeypatch.setattr(mb, "MAX_TOKENS", mx)
    monkeypatch.setattr(mb, "SKIP_TOKENS", mb.skip_tokens(skip))
    monkeypatch.setitem(mb.PADDINGS, "p", PADS)
    model, plans = _plans("ws", extras)
    sk = mb.skip_tokens(skip)
    for t in PADS:
        want = plans[0] if mn <= t <= mx and t not in sk else next(
            (p for p in plans[1:] if p.spec.lo <= t <= p.spec.hi), None)
        assert mb.pick(model, t) is want, t
    assert not mb.plan_bucket_refusals(plans, PADS)


def test_plan_old_closed_test_pins(monkeypatch):
    """Negative control: an extra plan picked by lo <= T <= hi (here T8 next to a main window whose negation gives
    T <= 8 at the T8 hint) pins T = 8; plan_window's halfway bounds do not (above)."""
    monkeypatch.setitem(mb.PADDINGS, "p", PADS)
    monkeypatch.setattr(mb, "MIN_TOKENS", 16)
    monkeypatch.setattr(mb, "MAX_TOKENS", 32)
    monkeypatch.setattr(mb, "SKIP_TOKENS", mb.skip_tokens("24"))

    def old(x):
        n = x.shape[0]
        lo, hi = mb.mkb_range_window()
        if lo < n < hi:
            return x + 1
        if 8 <= n <= 8:
            return x + 2
        return x + 3

    torch._dynamo.reset()
    x = torch.zeros(8, 4)
    torch._dynamo.mark_dynamic(x, 0)
    with pytest.raises(Exception, match="Constraints violated|specialized"):
        torch.compile(old, backend="eager", fullgraph=True)(x)
