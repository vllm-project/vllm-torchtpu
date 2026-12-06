# SPDX-License-Identifier: Apache-2.0
"""Decode megakernel adapter: the MLA weights the cut step takes in place as
the engine holds them (Serve.role "engine").

The bind passes the engine's own tensor (a parameter, or the attention
module's W_UK_T_dcp_qrep, which is neither), refuses one that does not hold
the step's own lay of it (the DCP group's heads in another order), refuses a
module that may write one, keeps it among the read-only operands the RO
digests cover, and the first call refuses an engine that replaced one after
the bind. CPU only, with fakes for the build.
"""

import pytest
import torch

from tests.runner.test_mk_alias_guard import ROLES, bind_through, call_operands
from vllm_torchtpu.runner import mk_alias

BF, F8 = torch.bfloat16, torch.float8_e4m3fn
HEADS, NOPE, LAT, QL = 4, 16, 128, 32
QB = "model.layers.0.self_attn.q_b_proj.weight"
WUK = "model.layers.0.self_attn.mla_attn.mla_attn.W_UK_T_dcp_qrep"
# The fake step's operands: ROLES, then q_b in its engine shape and W_UK of
# the group's heads, which the step takes as [heads nope, lat] (a reshape in
# the op).
EROLES = dict(
    ROLES,
    **{
        "wqb:t0#0": ("engine", (0, QB, "wqb"), (QL, 256), "float8_e4m3fn"),
        "wuk:t0#0": ("engine", (0, WUK, "wuk"), (HEADS * NOPE, LAT), "bfloat16"),
    },
)
EORDER = list(EROLES)


class _Lin(torch.nn.Module):
    def __init__(self, w):
        super().__init__()
        self.weight = torch.nn.Parameter(w, requires_grad=False)


class _Mla(torch.nn.Module):
    def __init__(self, wuk_qrep):
        super().__init__()
        self.W_UK_T_dcp_qrep = wuk_qrep


class _Attn(torch.nn.Module):
    def __init__(self, qb, wuk_qrep):
        super().__init__()
        self.q_b_proj = _Lin(qb)
        self.mla_attn = torch.nn.Module()
        self.mla_attn.mla_attn = _Mla(wuk_qrep)


class _Layer(torch.nn.Module):
    def __init__(self, qb, wuk_qrep):
        super().__init__()
        self.self_attn = _Attn(qb, wuk_qrep)


class _Model(torch.nn.Module):
    def __init__(self, qb, wuk_qrep):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([_Layer(qb, wuk_qrep)])


def engine(order=None):
    """The engine's q_b [q_lora, 256] e4m3 and W_UK_T of every TP rank (one
    head each), gathered in `order` (default the TP order) as the DCP group's
    all-gather lays W_UK_T_dcp_qrep; and the step's own lay of each (the
    heads in TP order) as wanted digests."""
    from vllm_torchtpu.runner import mk_program as MP

    g = torch.Generator().manual_seed(3)
    qb = (torch.randn((QL, 256), generator=g) * 0.1).to(F8)
    per = [torch.randn((1, NOPE, LAT), generator=g).to(BF) for _ in range(HEADS)]
    order = list(range(HEADS)) if order is None else order
    qrep = torch.cat([per[t] for t in order]).contiguous()
    lay = torch.cat(per).reshape(HEADS * NOPE, LAT)
    want = {
        "wqb:t0#0": (MP.digest_host(MP._np(qb)), [QL, 256], "float8_e4m3fn"),
        "wuk:t0#0": (MP.digest_host(MP._np(lay)), [HEADS * NOPE, LAT], "bfloat16"),
    }
    return _Model(qb, qrep), want


def side(**kw):
    inputs = {"order": EORDER, "outs": ["res.normed", "res"], "donate": []}
    inputs.update(kw)
    return {"inputs": inputs, "side_effects": "checked", "flag_rows": None}


def weights():
    return {"w_a": torch.randn((4, 128)).to(BF), "w_b": torch.randn((4, 128)).to(BF)}


def bind(monkeypatch, tmp_path, model, want, side_=None):
    return bind_through(
        monkeypatch,
        tmp_path,
        weights(),
        side_ or side(),
        roles=EROLES,
        model=model,
        want=want,
    )


def operands(op):
    xs = call_operands(op)
    return xs


def test_engine_tensors_bind_in_place(monkeypatch, tmp_path):
    """The bound operands are the engine's tensors themselves (no copy), the
    one in another shape reshaped in the op; each holds the step's lay; both
    count read-only, and the first call finds both still the engine's."""
    model, want = engine()
    op = bind(monkeypatch, tmp_path, model, want)
    attn = model.model.layers[0].self_attn
    assert op.args[EORDER.index("wqb:t0#0")] is attn.q_b_proj.weight
    assert op.args[EORDER.index("wuk:t0#0")] is attn.mla_attn.mla_attn.W_UK_T_dcp_qrep
    assert op.engine_pos == (EORDER.index("wqb:t0#0"), EORDER.index("wuk:t0#0"))
    assert op.info["engine_operands"] == 2
    assert op.info["engine_bytes"] == QL * 256 + HEADS * NOPE * LAT * 2
    assert op.info["engine_content"]["differ"] == 0
    assert op.info["reshaped_in_op"] == 1
    assert op.info["engine_read_only"] == 2
    assert "wqb:t0#0" not in op.alias_writes and "wuk:t0#0" not in op.alias_writes
    mk_alias.first_call(op, operands(op))
    assert op.engine_last == {"calls": 0, "operands": 2, "moved": 0, "first": []}


def test_engine_tensor_in_another_member_order_is_refused(monkeypatch, tmp_path):
    """Control: the group's all-gather in another member order than the
    step's head order (members rolled by one) holds other bytes than the
    step's lay, and the bind is refused, naming the operand and source."""
    model, want = engine(order=[1, 2, 3, 0])
    with pytest.raises(ValueError) as e:
        bind(monkeypatch, tmp_path, model, want)
    msg = str(e.value)
    assert "1 of 2 engine tensors taken in place do not hold the step's lay" in msg
    assert "'operand': 'wuk:t0#0'" in msg and WUK in msg


def test_engine_tensor_unlike_the_step_operand_is_refused(monkeypatch, tmp_path):
    """An engine tensor of another dtype than the step takes is refused."""
    model, want = engine()
    mla = model.model.layers[0].self_attn.mla_attn.mla_attn
    mla.W_UK_T_dcp_qrep = mla.W_UK_T_dcp_qrep.float()
    with pytest.raises(ValueError, match="the engine's .*W_UK_T_dcp_qrep is"):
        bind(monkeypatch, tmp_path, model, want)


@pytest.mark.parametrize(
    "side_, why",
    [
        (
            dict(side(), operand_writes={"written": {"wuk:t0#0": [1, 0]}}),
            "the build's writes record (1 TC, 0 SC writes)",
        ),
        (side(outs=["res.normed", "res", "wqb:t0#0@"]), "the sidecar's output"),
    ],
    ids=["writes-record", "output"],
)
def test_an_engine_tensor_the_module_may_write_is_refused(
    monkeypatch, tmp_path, side_, why
):
    """Control: a sidecar whose writes record (or outputs) marks an engine
    tensor written refuses the bind."""
    model, want = engine()
    with pytest.raises(ValueError) as e:
        bind(monkeypatch, tmp_path, model, want, side_)
    msg = str(e.value)
    assert "the module may write 1 engine tensors it takes in place" in msg
    assert why in msg


@pytest.mark.parametrize("which", ["wqb:t0#0", "wuk:t0#0"])
def test_an_engine_tensor_replaced_after_bind_is_caught(monkeypatch, tmp_path, which):
    """Control: an engine that replaces a tensor after the bind (the same
    values in a new buffer: a new parameter, a re-made module tensor) no
    longer reads what the step reads: the live check names it and the first
    call is refused."""
    model, want = engine()
    op = bind(monkeypatch, tmp_path, model, want)
    attn = model.model.layers[0].self_attn
    if which == "wqb:t0#0":
        attn.q_b_proj.weight = torch.nn.Parameter(
            attn.q_b_proj.weight.clone(), requires_grad=False
        )
    else:
        mla = attn.mla_attn.mla_attn
        mla.W_UK_T_dcp_qrep = mla.W_UK_T_dcp_qrep.clone()
    assert op.engine_live()["first"] == [which]
    with pytest.raises(ValueError, match="no longer the engine's"):
        mk_alias.first_call(op, operands(op))


def test_the_ro_digests_cover_the_engine_tensors(monkeypatch, tmp_path):
    """The engine tensors are among the read-only operands the RO digests
    take at bind; a write into one after the bind (planted) moves its digest
    and the check names it."""
    model, want = engine()
    op = bind(monkeypatch, tmp_path, model, want)
    op.ro_digest_bind()
    assert {"wqb:t0#0", "wuk:t0#0"} <= set(op.ro_bind)
    assert op.ro_digest_check()["n_differ"] == 0
    op.calls = 1
    mla = model.model.layers[0].self_attn.mla_attn.mla_attn
    mla.W_UK_T_dcp_qrep[0, 0, 0] += 1
    rep = op.ro_digest_check()
    assert rep["differ"] == ["wuk:t0#0"]


def test_the_rotary_table_in_bf16_gives_the_same_trig():
    """lay_rotary with bf16: half the bytes of the float32 table, and the
    fill's bf16 trig rows equal the float32 table's at every position."""
    from vllm_torchtpu.runner import mk_program as MP

    host = torch.randn((1000, 64), dtype=torch.float32).to(BF)
    dev = torch.device("cpu")
    t32, k32, n32, _ = MP.lay_rotary(host, dev, True, None)
    t16, k16, n16, _ = MP.lay_rotary(host, dev, True, None, bf16=True)
    assert t16.dtype == BF and k16 == k32 == 2 and n16 * 2 == n32
    pos = torch.arange(1000)
    a = MP.rotary_rows(t32, pos, k32).float().to(BF)
    b = MP.rotary_rows(t16, pos, k16).float().to(BF)
    assert torch.equal(a, b) and torch.equal(b, host)
    shared: dict = {}
    t1, _, laid, _ = MP.lay_rotary(host, dev, True, shared, bf16=True)
    t2, _, laid2, reused = MP.lay_rotary(host.clone(), dev, True, shared, bf16=True)
    assert t2 is t1 and (laid, laid2, reused) == (n16, 0, n16)
