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
