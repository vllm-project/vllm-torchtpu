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
"""MiniMax-M3 SP ping-pong (TPU_MINIMAX_M3_SP_PINGPONG=2), on CPU.

The TP ranks run as threads (test_sp_mode.py's harness). Each rank runs the
real `MiniMaxM3Model.forward`, decoder layer, SP gathers / reduce-scatters,
fused SP norm (interpret-mode Pallas), e4m3 o_proj all-to-all, MLP and MoE
code. The attention is a stand-in for the MSA op that does what the split
depends on: it reads the step's `AttentionMetadata` (the microbatch's, via
the ``microbatch`` map, when given), writes this call's per-token keys into a
paged cache through ``block_tables`` at the positions ``seq_lens`` and
``query_start_loc`` give, then attends (a causal running mean) over the
request's cached keys, prefix context included. Its rows must match the
``positions`` the model hands it. Two microbatches must give the one-batch
step's outputs bit for bit on the bf16 reduce-scatter path.
"""

import contextlib
import dataclasses
import threading
import types

import pytest
import torch
from torch.fx.experimental.symbolic_shapes import free_symbols
from torch import nn

pytest.importorskip("torch_tpu")

from tests.models.minimax_m3 import test_sp_mode as base  # noqa: E402
from vllm_torchtpu import envs  # noqa: E402
from vllm_torchtpu.distributed import pallas_all_reduce  # noqa: E402
from vllm_torchtpu.layers.adapter import token_padding  # noqa: E402
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata  # noqa: E402
from vllm_torchtpu.models.minimax_m3 import model as mm  # noqa: E402
from vllm_torchtpu.models.minimax_m3 import sp_o_proj  # noqa: E402
from vllm_torchtpu.models.minimax_m3.moe import MiniMaxM3MoE  # noqa: E402



# The ordering ops of the trace (CPU stand-ins with a node each in a graph).
@torch.library.custom_op("s4pp_test::after", mutates_args=())
def _after_op(t: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
    """`mm._ordered_after` on CPU: ``t`` (a copy), after ``after``."""
    return t.clone()


@_after_op.register_fake
def _(t, after):
    return torch.empty_like(t)


@torch.library.custom_op("s4pp_test::write", mutates_args=())
def _write_op(cache: torch.Tensor, k: torch.Tensor, seq_lens: torch.Tensor) -> torch.Tensor:
    """The MSA op's cache write (functional stand-in: a token the reads take)."""
    return k.new_zeros(())


@_write_op.register_fake
def _(cache, k, seq_lens):
    return k.new_empty(())


@torch.library.custom_op("s4pp_test::attend", mutates_args=())
def _attend_op(written: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """The MSA op's attention over the written cache (``h`` passed on)."""
    return h.clone()


@_attend_op.register_fake
def _(written, h):
    return torch.empty_like(h)


TP, H, K = base.TP, base.H, base.K
T = 512  # TP 4: 128-row shards (one sp_norm block), 64-row microbatch shards
PAGE = 16
SEQS = 8  # max_num_seqs of the metadata arrays
PAGES_PER_SEQ = 64  # up to 1024 tokens per request
E4M3 = torch.float8_e4m3fn

_EXTRA_ENV = {
    "TPU_MINIMAX_M3_SP_PINGPONG": 1,
    "TPU_MINIMAX_M3_SP_PINGPONG_MIN_TOKENS": 8192,
    "TPU_MINIMAX_M3_SP_FFN_PIECES": 1,
    "TPU_MINIMAX_M3_SP_FFN_GATHER_PIECES": True,
    "TPU_MINIMAX_M3_SP_ATTN_PIECES": False,
    "TPU_MINIMAX_M3_FFN_AG_PIECES": 1,
    "TPU_MINIMAX_M3_SP_E4M3_SHARED": False,
    "TPU_MINIMAX_M3_SHARED_IN_COMBINE": False,
    "TPU_MINIMAX_M3_ROUTE_BEFORE_GATHER": False,
    "TPU_MINIMAX_M3_SP_GATHER_WORDS": False,
    "TPU_MINIMAX_M3_SP_FP4_GATHER": False,
    "TPU_TP_PALLAS_SMALL_ALL_GATHER": False,
    "TPU_TP_PAIR_REDUCE_SCATTER_MIN_BYTES": 0,
}

_BF16 = dict(TPU_MINIMAX_M3_SP_MODE="full", TPU_MINIMAX_M3_SP_A2A_OPROJ="gather")
_TARGET = dict(base._TARGET)
_CONFIGS = {"bf16": _BF16, "target": _TARGET}


def _on(**kw):
    return dict(
        TPU_MINIMAX_M3_SP_PINGPONG=2, TPU_MINIMAX_M3_SP_PINGPONG_MIN_TOKENS=T, **kw
    )


def _env(monkeypatch, **kw):
    kw = {"TPU_MINIMAX_M3_SP_MIN_TOKENS": T, **kw}
    base._set_env(monkeypatch, **kw)
    for key, default in _EXTRA_ENV.items():
        monkeypatch.setattr(envs, key, kw.get(key, default), raising=False)


# ----------------------------------------------------------- step metadata
def _metadata(reqs, decodes=0):
    """Step metadata for requests [(context tokens, query tokens)] in row
    order; the first ``decodes`` are the decode segment."""
    seq_lens = torch.zeros(SEQS, dtype=torch.int32)
    qsl = torch.zeros(SEQS + 1, dtype=torch.int32)
    row = 0
    for i, (ctx, q) in enumerate(reqs):
        seq_lens[i] = ctx + q
        qsl[i] = row
        row += q
    qsl[len(reqs) :] = row
    # Request i owns pages scattered over the pool (not in request order).
    pages = torch.arange(SEQS * PAGES_PER_SEQ, dtype=torch.int32)
    pages = pages[torch.randperm(pages.numel(), generator=base._gen("pages"))]
    md = AttentionMetadata(
        input_positions=None,
        block_tables=pages,  # flat [SEQS * PAGES_PER_SEQ], as the runner's
        seq_lens=seq_lens,
        query_start_loc=qsl,
        request_distribution=torch.tensor(
            [decodes, decodes, len(reqs)], dtype=torch.int32
        ),
    )
    return md, row


def _positions(reqs, tokens):
    out = torch.cat([torch.arange(ctx, ctx + q) for ctx, q in reqs])
    return torch.cat([out, torch.zeros(tokens - out.numel(), dtype=torch.long)])


# -------------------------------------------------------------- stand-ins
class _Ctx:
    """The forward context: one per test, read by every rank thread."""

    attn_metadata = None


_CTX = _Ctx()


class _CacheAttn:
    """MSA stand-in over a paged per-layer, per-rank key cache (see module
    docstring). The cache starts with seeded prior keys, read as the prefix
    context."""

    def __init__(self, seed, rank, tp):
        self.a = base._randn((H, K), (*seed, rank), H**-0.5).to(torch.bfloat16)
        self.o_proj = base._Linear(K, H, (*seed, rank, "o"), reduce_results=True, tp=tp)
        self.qkv_proj = types.SimpleNamespace(quant_method=None, weight=self.a)
        self.prefix = f"layer{seed[0]}"
        self.cache = base._randn((SEQS * PAGES_PER_SEQ, PAGE, K), (*seed, rank, "kv"))
        self.calls: list = []

    def __call__(
        self,
        positions,
        x,
        index_reuse=None,
        project=True,
        row_amax=False,
        microbatch=None,
    ):
        if isinstance(x, tuple):
            x = (x[0].float() * x[1]).to(torch.bfloat16)
        keys = torch.tanh((x @ self.a).float())
        md = _CTX.attn_metadata[self.prefix]
        if microbatch is not None:
            md = microbatch(md)
        self.calls.append((x.shape[0], microbatch is not None))
        if microbatch is not None:
            # As the attention: the write waits for the previous MSA call.
            keys = microbatch.write_after(keys)
        if microbatch is not None:
            positions = microbatch.positions_of(positions)
        out = self._attend(positions, keys, md)
        if microbatch is not None:
            microbatch.attended(out)
        h = out.to(torch.bfloat16)
        if not project:
            return (h, None) if row_amax else h
        return self.o_proj(h)[0]

    def _attend(self, positions, keys, md):
        out = torch.zeros_like(keys)
        qsl, seq_lens = md.query_start_loc, md.seq_lens
        tables = md.block_tables.view(seq_lens.shape[0], -1)
        for i in range(int(md.request_distribution[2])):
            a, b = int(qsl[i]), int(qsl[i + 1])
            assert b > a, "a live request with no query rows"
            length = int(seq_lens[i])
            ctx = length - (b - a)
            pos = torch.arange(ctx, length)
            assert torch.equal(positions[a:b], pos), (positions[a:b], pos)
            self.cache[tables[i, pos // PAGE].long(), pos % PAGE] = keys[a:b]
            seen = torch.arange(length)
            vals = self.cache[tables[i, seen // PAGE].long(), seen % PAGE]
            run = vals.cumsum(0) / torch.arange(1, length + 1).unsqueeze(1)
            out[a:b] = run[ctx:]
        return out


class _Gate:
    """GateLinear's interface as MiniMaxM3MoE.router_logits reads it."""

    def __init__(self, seed):
        self.g = base._randn((H, 8), (*seed, "router"), H**-0.5)
        self._parameters: dict = {}

    def __call__(self, x):
        return x.float() @ self.g, None


_PAD = threading.local()


class _MaskedExperts(base._Experts):
    """Experts that zero the rows the token-padding mask marks; the mask is
    the rank thread's (`_thread_padding_of_rows`)."""

    def __call__(self, hidden_states, router_logits):
        out = super().__call__(hidden_states, router_logits)
        mask = getattr(_PAD, "mask", None)
        if mask is None:
            return out
        select = getattr(_PAD, "select", None)
        rows = (select(mask) if select is not None else mask)[: out.shape[0]]
        return torch.where(rows[:, None], torch.zeros_like(out), out)


@contextlib.contextmanager
def _thread_padding_of_rows(select):
    """token_padding.padding_of_rows per rank thread (the module's state is
    one global; the FFN under it makes collectives, so no lock)."""
    saved = getattr(_PAD, "select", None)
    _PAD.select = select
    try:
        yield
    finally:
        _PAD.select = saved


def _moe(seed, rank, tp):
    moe = object.__new__(MiniMaxM3MoE)
    nn.Module.__init__(moe)
    moe.gate = _Gate(seed)
    moe.experts = _MaskedExperts(seed, rank, tp)
    return moe


def _layer(idx, rank, tp):
    layer = object.__new__(mm.MiniMaxM3DecoderLayer)
    nn.Module.__init__(layer)
    layer.is_moe_layer = bool(idx % 2)
    layer.tp_size = TP
    layer.self_attn = _CacheAttn((idx, "attn"), rank, tp)
    if layer.is_moe_layer:
        layer.block_sparse_moe = _moe((idx, "moe"), rank, tp)
    else:
        layer.mlp = base._mlp((idx, "mlp"), rank, tp)
    layer.input_layernorm = base._Norm((idx, "in"))
    layer.post_attention_layernorm = base._Norm((idx, "post"))
    if envs.TPU_MINIMAX_M3_SP_FUSED_NORM:
        op = base._fused_norm_op
        layer._add_norm_quant = op
        layer._add_norm_rows = lambda s, u, w: op(s, u, w)[1:]
        layer._add_res = lambda s, u, w: op(s, u, w)[:1]
    if envs.TPU_MINIMAX_M3_SP_A2A_OPROJ != "off":
        setattr(layer.self_attn.o_proj, sp_o_proj.PREPARED_ATTR, True)
    return layer


def _model(rank, tp, aux, sharded):
    model = object.__new__(mm.MiniMaxM3Model)
    nn.Module.__init__(model)
    model.layers = nn.ModuleList(_layer(i, rank, tp) for i in range(4))
    model.norm = base._Norm(("final",))
    model.aux_hidden_state_layers = tuple(aux)
    model.aux_rows_sharded = sharded
    model.final_rows_sharded = sharded
    model.tp_size = TP
    model.sp_mode = "full"
    model.index_reuse = False
    return model


@pytest.fixture(name="tp")
def tp_fixture(monkeypatch):
    g = base._install_tp(monkeypatch)
    monkeypatch.setattr(mm, "get_tp_group", g.group)
    monkeypatch.setattr(mm, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(mm, "get_forward_context", lambda: _CTX)
    monkeypatch.setattr(token_padding, "padding_of_rows", _thread_padding_of_rows)
    monkeypatch.setattr(mm, "_ordered_after", torch.ops.s4pp_test.after)
    monkeypatch.setattr(
        mm,
        "_sp_step",
        lambda n, size: n >= envs.TPU_MINIMAX_M3_SP_MIN_TOKENS and n % size == 0,
    )
    # Rank threads share torch's intra-op pool: one thread, so a CPU matmul's
    # rounding does not vary with the split.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield g
    torch.set_num_threads(threads)


def _run(
    tp,
    monkeypatch,
    reqs,
    decodes=0,
    aux=(0, 2, 4),
    sharded=False,
    tokens=T,
    pad=True,
    **kw,
):
    """Every rank's (hidden, aux) and models for one step over ``reqs``;
    rows past the requests are padding (masked in the MoE unless not
    ``pad``)."""
    _env(monkeypatch, **kw)
    md, real = _metadata(reqs, decodes)
    _CTX.attn_metadata = {f"layer{i}": md for i in range(4)}
    x = base._randn((tokens, H), ("x",), 1.0).to(torch.bfloat16)
    positions = _positions(reqs, tokens)
    mask = torch.zeros(tokens + 8, dtype=torch.bool)
    mask[real:tokens] = True
    if not pad:
        mask = None
    models = [None] * TP
    tp.calls.clear()

    def run(r):
        _PAD.mask, _PAD.select = mask, None
        models[r] = _model(r, tp, aux, sharded)
        return mm.MiniMaxM3Model.forward(models[r], None, positions, inputs_embeds=x)

    return tp.run(run), models


def _assert_same(outs, want):
    # A ping-pong step returns all the step's rows even when the unsplit one
    # returns this rank's row block (`final_rows_sharded`): the blocks of
    # every rank, in rank order.
    full = torch.cat([ref[0] for ref in want])
    for got, ref in zip(outs, want):
        if got[0].shape[0] == ref[0].shape[0]:
            assert torch.equal(got[0], ref[0])
        else:
            assert torch.equal(got[0], full)
        assert len(got[1]) == len(ref[1])
        for a, b in zip(got[1], ref[1]):
            assert torch.equal(a, b)


_CASES = {
    # (requests [(context, query)], decode segment)
    "straddle": ([(0, 200), (0, 312)], 0),
    "several": ([(16, 40), (0, 100), (32, 90), (0, 150), (8, 132)], 0),
    "long_prefix": ([(300, 512)], 0),
    "boundary": ([(0, 256), (5, 256)], 0),
    "padded_tail": ([(0, 180), (20, 220)], 0),
    "b_all_padding": ([(40, 200)], 0),
    "decode_front": ([(50, 1), (70, 1), (0, 300), (10, 210)], 2),
}


# ------------------------------------------------------------ bit-exact
@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("case", list(_CASES))
@pytest.mark.parametrize("name", list(_CONFIGS))
def test_pingpong_bit_exact(tp, monkeypatch, name, case, sharded):
    """Two microbatches give the one-batch step's hidden states and aux
    states bit for bit (bf16 reduce-scatter, SP_QRS off), in the unsplit
    layout: all rows, or this rank's standard row shard (``sharded``)."""
    reqs, decodes = _CASES[case]
    cfg = _CONFIGS[name]
    want, _ = _run(tp, monkeypatch, reqs, decodes, sharded=sharded, **cfg)
    calls1 = list(tp.calls)
    outs, models = _run(tp, monkeypatch, reqs, decodes, sharded=sharded, **_on(**cfg))
    calls2 = list(tp.calls)
    _assert_same(outs, want)
    base._flags_restored(models)
    # Every layer: one attention call per microbatch, on its rows, with its
    # metadata map; one reduce-scatter (FFN) per microbatch and layer.
    for model in models:
        for layer in model.layers:
            assert layer.self_attn.calls == [(T // 2, True), (T // 2, True)]
    assert calls2.count("rs") == 2 * calls1.count("rs")
    assert "ar" not in calls2
    rows = (T // TP) if sharded else T
    assert want[0][0].shape == (rows, H)


def test_pingpong_padding_mask_matters(tp, monkeypatch):
    """The padded-tail case's MoE mask zeroes rows (so the bit-exact test
    checks that each half's FFN reads its own rows of the mask)."""
    reqs = _CASES["padded_tail"][0]
    masked, _ = _run(tp, monkeypatch, reqs, **_on(**_TARGET))
    unmasked, _ = _run(tp, monkeypatch, reqs, pad=False, **_on(**_TARGET))
    assert not torch.equal(masked[0][0], unmasked[0][0])


def test_pingpong_attention_reads_prefix(tp, monkeypatch):
    """The prefix context changes the output (the stand-in reads the cached
    keys before the chunk), so the split is tested against it."""
    a, _ = _run(tp, monkeypatch, [(300, 512)], **_on(**_BF16))
    b, _ = _run(tp, monkeypatch, [(0, 512)], **_on(**_BF16))
    assert not torch.equal(a[0][0], b[0][0])


# ------------------------------------------------------------- metadata
def _reference_split(reqs, half):
    """Host-side split (as vLLM's ubatch slicing): per half, the live
    requests' (seq_len, query rows), in order."""
    out = ([], [])
    row = 0
    for ctx, q in reqs:
        a, b = row, row + q
        if a < half:
            n = min(b, half) - a
            out[0].append((ctx + n, n))
        if b > half:
            n = b - max(a, half)
            out[1].append((ctx + q, n))
        row = b
    return out


@pytest.mark.parametrize("case", list(_CASES))
def test_microbatch_metadata_matches_host_split(case):
    reqs, decodes = _CASES[case]
    md, _ = _metadata(reqs, decodes)
    half = T // 2
    ref = _reference_split(reqs, half)
    tables = md.block_tables.view(SEQS, -1)
    for index in (0, 1):
        got = mm._PingPongMetadata(index, half)(md)
        n = int(got.request_distribution[2])
        assert n == len(ref[index])
        qsl = got.query_start_loc
        assert int(qsl[0]) == 0 and int(qsl[n]) <= half
        assert [
            (int(got.seq_lens[i]), int(qsl[i + 1] - qsl[i])) for i in range(n)
        ] == ref[index]
        first = 0 if index == 0 else len(reqs) - n
        got_tables = got.block_tables.view(SEQS, -1)
        assert torch.equal(got_tables[:n], tables[first : first + n])
        assert got.block_tables.shape == md.block_tables.shape
        assert got.query_start_loc.shape == md.query_start_loc.shape
        d = got.request_distribution.tolist()
        live_decodes = sum(1 for i in range(decodes) if (i >= first and i < first + n))
        assert d[0] == d[1] == live_decodes
        assert got.request_distribution.dtype == torch.int32


def test_microbatch_metadata_is_shared_per_step_object():
    md, _ = _metadata(_CASES["straddle"][0])
    split = mm._PingPongMetadata(1, T // 2)
    assert split(md) is split(md)
    other = dataclasses.replace(md)
    assert split(other) is not split(md)


# ------------------------------------------------------------ fallbacks
def _spy_pingpong(monkeypatch):
    seen = []
    real = mm.MiniMaxM3DecoderLayer.forward_sp_pingpong

    def spy(self, *a):
        seen.append(1)
        return real(self, *a)

    monkeypatch.setattr(mm.MiniMaxM3DecoderLayer, "forward_sp_pingpong", spy)
    return seen


def test_pingpong_below_min_tokens_is_unsplit(tp, monkeypatch):
    seen = _spy_pingpong(monkeypatch)
    reqs = _CASES["straddle"][0]
    want, _ = _run(tp, monkeypatch, reqs, **_TARGET)
    outs, _ = _run(
        tp,
        monkeypatch,
        reqs,
        **dict(_on(**_TARGET), TPU_MINIMAX_M3_SP_PINGPONG_MIN_TOKENS=T + 1),
    )
    _assert_same(outs, want)
    assert not seen


def test_pingpong_untiled_halves_fall_back(tp, monkeypatch):
    """576 tokens at TP 4: 72-row halves per rank, not whole 32-row tiles:
    the step runs unsplit, with the unsplit bits."""
    seen = _spy_pingpong(monkeypatch)
    reqs = [(0, 300), (10, 276)]
    kw = dict(_BF16, TPU_MINIMAX_M3_SP_MIN_TOKENS=576)
    want, _ = _run(tp, monkeypatch, reqs, tokens=576, **kw)
    outs, _ = _run(
        tp,
        monkeypatch,
        reqs,
        tokens=576,
        **dict(_on(**kw), TPU_MINIMAX_M3_SP_PINGPONG_MIN_TOKENS=576),
    )
    _assert_same(outs, want)
    assert not seen
    assert not mm._pingpong_step(576, TP)
    assert mm._pingpong_step(512, TP) is False  # knob off in this env
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(envs, "TPU_MINIMAX_M3_SP_PINGPONG", 2, raising=False)
        mp.setattr(envs, "TPU_MINIMAX_M3_SP_PINGPONG_MIN_TOKENS", 512, raising=False)
        assert mm._pingpong_step(512, TP)
        assert mm._pingpong_step(8192, 8)  # production: 512-row halves per rank
        assert not mm._pingpong_step(256, TP)  # below the minimum


def test_pingpong_foreign_metadata_falls_back(tp, monkeypatch):
    """Metadata that is not per-layer AttentionMetadata: unsplit."""
    seen = _spy_pingpong(monkeypatch)
    monkeypatch.setattr(
        mm,
        "get_forward_context",
        lambda: types.SimpleNamespace(attn_metadata={"x": object()}),
    )
    assert not mm._pingpong_metadata_ok()
    monkeypatch.setattr(
        mm, "get_forward_context", lambda: types.SimpleNamespace(attn_metadata=None)
    )
    assert mm._pingpong_metadata_ok()  # nothing bound (profiling): split
    monkeypatch.setattr(mm, "get_forward_context", lambda: _CTX)
    _CTX.attn_metadata = {"layer0": _metadata([(0, T)])[0]}
    assert mm._pingpong_metadata_ok()
    assert not seen


def test_default_off_never_splits(tp, monkeypatch):
    """Knob at its default (1): the forward makes the unsplit calls."""
    seen = _spy_pingpong(monkeypatch)
    _run(tp, monkeypatch, _CASES["several"][0], **_TARGET)
    assert not seen


# ------------------------------------------------------- config checks
def test_env_defaults(monkeypatch):
    for key in ("TPU_MINIMAX_M3_SP_PINGPONG", "TPU_MINIMAX_M3_SP_PINGPONG_MIN_TOKENS"):
        monkeypatch.delenv(key, raising=False)
    assert envs.environment_variables["TPU_MINIMAX_M3_SP_PINGPONG"]() == 1
    assert envs.environment_variables["TPU_MINIMAX_M3_SP_PINGPONG_MIN_TOKENS"]() == 8192


@pytest.mark.parametrize(
    "key,value",
    [
        ("TPU_MINIMAX_M3_FFN_AG_PIECES", 2),
        ("TPU_MINIMAX_M3_SP_FFN_PIECES", 2),
        ("TPU_MINIMAX_M3_SP_ATTN_PIECES", True),
    ],
)
def test_pingpong_refuses_pieces(monkeypatch, key, value):
    _env(monkeypatch, **_on(**{key: value}))
    with pytest.raises(ValueError, match="replaces the SP row pieces"):
        mm._check_pingpong()


def test_pingpong_refuses_other_counts(monkeypatch):
    _env(monkeypatch, TPU_MINIMAX_M3_SP_PINGPONG=3)
    with pytest.raises(ValueError, match="only 1"):
        mm._check_pingpong()
    _env(monkeypatch, TPU_MINIMAX_M3_SP_PINGPONG=1, TPU_MINIMAX_M3_FFN_AG_PIECES=2)
    mm._check_pingpong()  # off: the pieces knobs are not its business
    _env(monkeypatch, TPU_MINIMAX_M3_SP_PINGPONG=0)
    mm._check_pingpong()


# --------------------------------------------------------------- G1 (QRS)
def _e4m3_rs(tp):
    """Stand-in for a G1 e4m3-payload reduce-scatter: each rank's chunk for
    each destination sent as e4m3 with one f32 absmax scale per lane of that
    chunk, summed in f32 (not row-local: per-microbatch chunks change the
    scales). Logged as "qrs"."""

    def reduce_scatter(ranks, x):
        assert list(ranks) == list(range(tp.n)) and x.dim() == 2
        if tp.rank == 0:
            tp.calls.append("qrs")
        chunk = x.float().chunk(tp.n, 0)
        scale = [c.abs().amax(0, keepdim=True).clamp(min=1e-30) / 448.0 for c in chunk]
        sent = [(c / s).to(E4M3).float() * s for c, s in zip(chunk, scale)]
        parts = tp._exchange(sent)
        return sum(p[tp.rank] for p in parts).to(x.dtype)

    return reduce_scatter


def _ring_e4m3_rs(tp):
    """A G1 reduce-scatter with the qar_reduce_scatter e4m3 payload's wire
    numerics (its `quantize_e4m3` / `dequantize`: e4m3 values, one bf16
    scale per QROWS rows and lane): each destination's chunk accumulated
    along a ring of the other ranks in f32, requantized at every hop, then
    its own chunk added. Logged as "qrs"."""
    import jax.numpy as jnp
    import numpy as np

    from vllm_torchtpu.kernels.collectives import qar_reduce_scatter as qrs

    def hop(acc):
        rows = acc.shape[0]
        pad = -rows % qrs.QROWS
        a = jnp.asarray(np.pad(acc.numpy(), ((0, pad), (0, 0))))
        q, sc = qrs.quantize_e4m3(a)
        return torch.from_numpy(np.asarray(qrs.dequantize(q, sc)))[:rows]

    def reduce_scatter(ranks, x):
        assert list(ranks) == list(range(tp.n)) and x.dim() == 2
        if tp.rank == 0:
            tp.calls.append("qrs")
        parts = tp._exchange(list(x.float().chunk(tp.n, 0)))
        me = tp.rank
        acc = parts[(me + 1) % tp.n][me]
        for step in range(2, tp.n):
            acc = hop(acc) + parts[(me + step) % tp.n][me]
        return (hop(acc) + parts[me][me]).to(x.dtype)

    return reduce_scatter


def test_pingpong_g1_kernel(tp, monkeypatch):
    """SP_QRS on with the real e4m3 payload (SP_QRS_PAYLOADS_IMPLEMENTED):
    every per-microbatch reduce-scatter goes through the armed op, and two
    microbatches stay within the e4m3 bound (0.05 rel) of one, with the
    kernel's wire quantization and per-hop requantization."""
    assert "e4m3" in envs.SP_QRS_PAYLOADS_IMPLEMENTED
    monkeypatch.setattr(pallas_all_reduce, "reduce_scatter", _ring_e4m3_rs(tp))
    reqs = _CASES["several"][0]
    cfg = dict(_TARGET, TPU_MINIMAX_M3_SP_QRS=True)
    want, _ = _run(tp, monkeypatch, reqs, **cfg)
    assert tp.calls.count("qrs") == 4 and "rs" not in tp.calls
    outs, _ = _run(tp, monkeypatch, reqs, **_on(**cfg))
    assert tp.calls.count("qrs") == 8 and "rs" not in tp.calls
    for got, ref in zip(outs, want):
        assert base._rel(got[0], ref[0]) < 0.05, base._rel(got[0], ref[0])
        for a, b in zip(got[1], ref[1]):
            assert base._rel(a, b) < 0.05


def test_pingpong_g1_emulated(tp, monkeypatch):
    """SP_QRS on: every per-microbatch reduce-scatter goes through
    `_reduce_scatter_rows`' armed op (here an e4m3-payload emulation), none
    through XLA's; two microbatches stay within the e4m3 bound (0.05 rel)
    of one."""
    monkeypatch.setattr(pallas_all_reduce, "reduce_scatter", _e4m3_rs(tp))
    reqs = _CASES["several"][0]
    cfg = dict(_TARGET, TPU_MINIMAX_M3_SP_QRS=True)
    want, _ = _run(tp, monkeypatch, reqs, **cfg)
    assert tp.calls.count("qrs") == 4 and "rs" not in tp.calls
    outs, _ = _run(tp, monkeypatch, reqs, **_on(**cfg))
    assert tp.calls.count("qrs") == 8 and "rs" not in tp.calls
    for got, ref in zip(outs, want):
        assert base._rel(got[0], ref[0]) < 0.05, base._rel(got[0], ref[0])
        for a, b in zip(got[1], ref[1]):
            assert base._rel(a, b) < 0.05


# ------------------------------------------------------ Dynamo trace
def _ranked(dcp_rank, cache, seq_lens, block_tables, query_start_loc, request_distribution):
    return (
        dcp_rank * 0
        + cache[0, 0, 0] * 0
        + seq_lens.sum()
        + block_tables.sum()
        + query_start_loc.sum()
        + request_distribution.sum()
    )


def _dcp_op(metadata, cache, *, dcp_rank):
    """As the DCP MSA op: the DCP rank (a keyword argument) and the cache
    are first read by a call whose later arguments are the metadata."""
    return _ranked(
        dcp_rank,
        cache,
        metadata.seq_lens,
        metadata.block_tables,
        metadata.query_start_loc,
        metadata.request_distribution,
    )


class _TraceAttn(_CacheAttn):
    """A traceable stand-in: reads its cache, then the (microbatch's)
    metadata tensors in the MSA ops' order, into its rows."""

    def __init__(self, seed, rank, tp):
        super().__init__(seed, rank, tp)
        self.lane = torch.zeros(1, dtype=torch.int32)

    def __call__(
        self,
        positions,
        x,
        index_reuse=None,
        project=True,
        row_amax=False,
        microbatch=None,
    ):
        if isinstance(x, tuple):
            x = (x[0].float() * x[1]).to(torch.bfloat16)
        h = torch.tanh((x @ self.a).float())
        # The rope reads positions after the qkv product (first use).
        if microbatch is not None:
            positions = microbatch.positions_of(positions)
        h = h + positions[:, None].float() * 0.0
        md = _CTX.attn_metadata[self.prefix]
        cache = self.cache
        extra = {"dcp_rank": self.lane}
        if microbatch is not None:
            md = microbatch(md, extra["dcp_rank"], cache)
        # As the MSA op: the cache write takes the keys and seq_lens (not
        # request_distribution), then the attention reads the written cache.
        k = h[:, :1].to(torch.bfloat16)
        s = _dcp_op(md, cache, **extra)
        h = (h + s.float() * 1e-6 + cache[0, 0, 0] * 1e-6).to(torch.bfloat16)
        if microbatch is not None:
            k = microbatch.write_after(k)
        h = torch.ops.s4pp_test.attend(
            torch.ops.s4pp_test.write(cache, k, md.seq_lens), h
        )
        if microbatch is not None:
            microbatch.attended(h)
        if not project:
            return (h, None) if row_amax else h
        return self.o_proj(h)[0]


_TRACED: list = []  # the last `_signature` trace's graph module


def _signature(monkeypatch, tokens, **kw):
    """(graph_signature, node count) of the whole model's fullgraph Dynamo
    trace at TP 1 (test_sp_pieces' identity collectives), dynamic in the
    token count as the warmup traces a bucket group."""
    from tests.models.minimax_m3 import test_sp_pieces as pieces
    from vllm_torchtpu.compilation import shape_variants

    _env(monkeypatch, **kw)
    g = pieces._IdentityTP()
    for name in ("reduce_scatter", "all_gather", "all_reduce"):
        monkeypatch.setattr(mm, f"tensor_model_parallel_{name}", getattr(g, name))
    monkeypatch.setattr(sp_o_proj, "tensor_model_parallel_all_gather", g.all_gather)
    monkeypatch.setattr(sp_o_proj, "all_to_all_rows", g.all_to_all_rows)
    monkeypatch.setattr(sp_o_proj, "get_tp_group", g.group)
    monkeypatch.setattr(mm, "get_tp_group", g.group)
    monkeypatch.setattr(pallas_all_reduce, "armed_rank", lambda ranks: pieces._RANK)
    monkeypatch.setattr(base.quant, "_e4m3_matmul", pieces._e4m3_matmul)
    monkeypatch.setattr(mm, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(mm, "get_forward_context", lambda: _CTX)
    monkeypatch.setattr(
        mm, "_sp_step", lambda n, size: n >= envs.TPU_MINIMAX_M3_SP_MIN_TOKENS
    )
    monkeypatch.setitem(globals(), "_CacheAttn", _TraceAttn)
    monkeypatch.setattr(mm, "_ordered_after", torch.ops.s4pp_test.after)
    md, _ = _metadata([(0, 100), (16, tokens - 100)])
    _CTX.attn_metadata = {f"layer{i}": md for i in range(4)}
    _PAD.mask = None
    model = _model(0, g, (), False)
    model.tp_size = 1
    for layer in model.layers:
        layer.tp_size = 1
        if layer.is_moe_layer:
            layer.block_sparse_moe.experts.moe_config = pieces._MoeConfig()
    graphs = []
    traced = _TRACED
    traced.clear()

    def backend(gm, example_inputs):
        # The symbols the graph's computed sizes are made of: one, the
        # token count. A size made of another input's own length (e.g. a
        # slice of positions, min(len(positions), end) - start) stays
        # symbolic in the per-bucket compile on TPU ("SymIntArrayRef
        # expected to contain only concrete integers").
        symbols = set()
        for node in gm.graph.nodes:
            value = node.meta.get("example_value", node.meta.get("val"))
            # (A view of an input, e.g. positions' full-length narrow, has
            # that input's sizes; what is computed from it counts.)
            view_of_input = (
                "narrow" in str(node.target)
                and node.args
                and getattr(node.args[0], "op", None) == "placeholder"
            )
            if (
                node.op != "placeholder"
                and not view_of_input
                and isinstance(value, torch.Tensor)
            ):
                symbols |= free_symbols(value)
        graphs.append(
            (shape_variants.graph_signature(gm), len(gm.graph.nodes), len(symbols))
        )
        traced.append(gm)
        return gm.forward

    torch._dynamo.reset()
    x = torch.randn(tokens, H).to(torch.bfloat16)
    pos = _positions([(0, 100), (16, tokens - 100)], tokens)
    torch._dynamo.mark_dynamic(x, 0)
    torch._dynamo.mark_dynamic(pos, 0)
    fn = torch.compile(
        lambda p, e: mm.MiniMaxM3Model.forward(model, None, p, inputs_embeds=e),
        backend=backend,
        fullgraph=True,
    )
    out = fn(pos, x)
    torch._dynamo.reset()
    assert len(graphs) == 1
    return graphs[0], out


def test_pingpong_trace_keeps_the_signature(monkeypatch):
    """The ping-pong trace (fullgraph: the in-graph metadata split, the
    microbatch loop) takes the unsplit trace's inputs in the same order, so
    shape_variants can hand a bucket between them; it has more nodes. (The
    traced stand-in folds the metadata into its rows, so the outputs differ
    by design; the bit-exact tests above run eagerly.)"""
    kw = dict(_BF16, TPU_MINIMAX_M3_SP_MIN_TOKENS=256)
    (off_sig, off_nodes, off_symbols), _ = _signature(monkeypatch, 512, **kw)
    (on_sig, on_nodes, on_symbols), _ = _signature(monkeypatch, 512, **_on(**kw))
    assert on_sig == off_sig
    assert on_symbols == off_symbols == 1
    assert on_nodes > off_nodes


def _ancestors(node):
    seen, todo = set(), [node]
    while todo:
        for a in todo.pop().all_input_nodes:
            if a not in seen:
                seen.add(a)
                todo.append(a)
    return seen


def _cache_writes(monkeypatch, **kw):
    """(write nodes, attend nodes, cache-read nodes) of the model trace."""
    _signature(monkeypatch, 512, **kw)
    (gm,) = _TRACED
    nodes = list(gm.graph.nodes)
    writes = [n for n in nodes if "s4pp_test.write" in str(n.target)]
    attends = [n for n in nodes if "s4pp_test.attend" in str(n.target)]
    caches = {n.args[0] for n in writes}
    # The metadata split's reads (first elements, by select views); the
    # stand-in op's own reads model the reads of the cache it wrote.
    reads = [
        n
        for n in nodes
        if "select" in str(n.target) and any(a in caches for a in n.all_input_nodes)
    ]
    return writes, attends, reads


def test_pingpong_cache_writes_are_ordered(monkeypatch):
    """XLA updates a cache in place (a donated buffer) only if the update
    follows every read of the version it replaces; else it copies the whole
    cache (+21 ms per layer at 8K, 8 GB caches, on TPU). Unsplit: one write
    per layer, each after the previous layer's attention by data flow.
    Ping-pong: two writes per layer (A's, B's), and each MSA call's write
    depends on the previous call's attention output (A's -> B's of a layer,
    B's -> the next layer's A, for scale pages shared across layers); every
    other read of a cache (the metadata split's) feeds a write."""
    kw = dict(_BF16, TPU_MINIMAX_M3_SP_MIN_TOKENS=256)
    writes, attends, _ = _cache_writes(monkeypatch, **kw)
    layers = len(writes)
    assert layers == len(attends) == 4
    writes, attends, reads = _cache_writes(monkeypatch, **_on(**kw))
    assert len(writes) == len(attends) == 2 * layers
    for i in range(1, len(writes)):
        assert attends[i - 1] in _ancestors(writes[i]), i
    assert reads, "the metadata split reads the caches"
    for r in reads:
        # The write of that cache next in program order (the version the
        # read sees is the one that write replaces) waits for it.
        (cache,) = r.all_input_nodes
        order = {n: i for i, n in enumerate(r.graph.nodes)}
        later = [w for w in writes if w.args[0] is cache and order[w] > order[r]]
        assert later and r in _ancestors(later[0]), r
