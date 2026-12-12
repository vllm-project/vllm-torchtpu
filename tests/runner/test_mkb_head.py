# SPDX-License-Identifier: Apache-2.0
"""TPU_MINIMAX_M3_MK_HEAD (runner/mkb_head.py): the gate, the refusals, the
traced head body's routing between the MKB head stage and
compute_selected_logits, the swap in `_fused_post_body_fns`, and the jax
body's bits against the served head composition (8 CPU devices, Pallas
interpret; run with XLA_FLAGS=--xla_force_host_platform_device_count=8)."""

import functools
import types

import numpy as np
import pytest
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.runner import mkb_head

E4M3 = torch.float8_e4m3fn


def _model(vs=25008, h=64, dtype=E4M3, scale=True, org=200064, **proc):
    lm_head = torch.nn.Module()
    lm_head.weight = torch.nn.Parameter(
        torch.zeros(vs, h).to(dtype), requires_grad=False
    )
    lm_head.bias = None
    if scale:
        lm_head.weight_scale = torch.nn.Parameter(
            torch.ones(1, vs), requires_grad=False
        )
    processor = types.SimpleNamespace(
        org_vocab_size=org,
        logits_as_input=proc.get("logits_as_input", False),
        soft_cap=proc.get("soft_cap"),
        scale=proc.get("logit_scale", 1.0),
    )
    return types.SimpleNamespace(lm_head=lm_head, logits_processor=processor)


@pytest.fixture
def head_env(monkeypatch):
    def set_env(on=True, max_tokens=24):
        monkeypatch.setenv("TPU_MINIMAX_M3_MK_HEAD", "1" if on else "0")
        monkeypatch.setenv("TPU_MINIMAX_M3_MK_HEAD_MAX_TOKENS", str(max_tokens))

    return set_env


def test_head_tokens_follow_head_stage_applies(head_env):
    head_env(max_tokens=24)
    assert mkb_head.head_tokens() == frozenset({8, 16, 24})
    head_env(max_tokens=32)
    assert mkb_head.head_tokens() == frozenset({8, 16, 24, 32})
    head_env(on=False)
    assert mkb_head.head_tokens() == frozenset()


def test_build_off_without_the_flag(head_env):
    head_env(on=False)
    assert not envs.TPU_MINIMAX_M3_MK_HEAD
    assert mkb_head.build(_model()) is None


def test_refusal_accepts_the_served_e4m3_head():
    assert mkb_head.refusal(_model(), 8) is None


@pytest.mark.parametrize(
    "kw, needle",
    [
        (dict(dtype=torch.bfloat16), "e4m3"),
        (dict(scale=False), "e4m3"),
        (dict(soft_cap=30.0), "logits processor"),
        (dict(logit_scale=0.5), "logits processor"),
        (dict(logits_as_input=True), "logits processor"),
        (dict(vs=25000, org=200064 + 8 * 25008), "does not cover"),
        (dict(vs=25001), "does not cover"),
    ],
)
def test_refusal_reasons(kw, needle):
    reason = mkb_head.refusal(_model(**kw), 8)
    assert reason is not None and needle in reason, reason


def test_build_refuses_without_the_armed_rank(head_env, monkeypatch, caplog):
    head_env()
    import vllm.distributed

    from vllm_torchtpu.distributed import pallas_all_reduce

    monkeypatch.setattr(
        vllm.distributed,
        "get_tp_group",
        lambda: types.SimpleNamespace(ranks=list(range(8))),
    )
    monkeypatch.setattr(pallas_all_reduce, "armed_for", lambda ranks: None)
    monkeypatch.setattr(pallas_all_reduce, "armed_rank", lambda ranks: None)
    built = []
    monkeypatch.setattr(mkb_head, "_build_op", lambda *a: built.append(a))
    assert mkb_head.build(_model()) is None
    assert not built


def test_build_arms_with_the_rank_and_mesh(head_env, monkeypatch):
    head_env(max_tokens=16)
    import vllm.distributed

    from vllm_torchtpu.distributed import pallas_all_reduce

    rank = torch.tensor([[3]], dtype=torch.int32)
    mesh = object()
    monkeypatch.setattr(
        vllm.distributed,
        "get_tp_group",
        lambda: types.SimpleNamespace(ranks=list(range(8))),
    )
    monkeypatch.setattr(
        pallas_all_reduce, "armed_for", lambda r: types.SimpleNamespace(mesh=mesh)
    )
    monkeypatch.setattr(pallas_all_reduce, "armed_rank", lambda r: rank)
    calls = []
    monkeypatch.setattr(
        mkb_head, "_build_op", lambda *a: calls.append(a) or "op"
    )
    head = mkb_head.build(_model())
    assert head == mkb_head.MkbHead("op", rank, frozenset({8, 16}), 200064)
    assert calls == [(mesh, 8, 200064)]


def _routing_head():
    calls = []

    def op(*args):
        calls.append(args)
        return torch.full((args[1].shape[0], 4), 7.0)

    head = mkb_head.MkbHead(
        op, torch.tensor([[2]], dtype=torch.int32), frozenset({8, 16, 24}), 4
    )
    served_calls = []

    def served(runner, hidden, idx):
        served_calls.append((hidden.shape[0], idx.shape[0]))
        return torch.zeros((idx.shape[0], 4))

    runner = types.SimpleNamespace(model=_model(vs=32, h=16, org=200))
    return head, served, runner, calls, served_calls


@pytest.mark.parametrize("t", [8, 16, 24])
def test_selected_logits_takes_the_mkb_head_at_its_tokens(t):
    head, served, runner, calls, served_calls = _routing_head()
    hidden = torch.zeros((t, 16), dtype=torch.bfloat16)
    idx = torch.arange(5, dtype=torch.int64)
    out = mkb_head.selected_logits(head, served, runner, hidden, idx)
    assert (out == 7.0).all() and not served_calls
    (args,) = calls
    assert args[0] is head.rank
    assert args[1].dtype == torch.int32 and args[1].tolist() == idx.tolist()
    assert args[2] is hidden
    assert args[3] is runner.model.lm_head.weight
    assert args[4] is runner.model.lm_head.weight_scale


@pytest.mark.parametrize(
    "t, dtype, use_head",
    [(32, torch.bfloat16, True), (40, torch.bfloat16, True),
     (16, torch.float32, True), (16, torch.bfloat16, False)],
)
def test_selected_logits_keeps_the_served_head_otherwise(t, dtype, use_head):
    head, served, runner, calls, served_calls = _routing_head()
    hidden = torch.zeros((t, 16), dtype=dtype)
    idx = torch.arange(5, dtype=torch.int32)
    mkb_head.selected_logits(head if use_head else None, served, runner, hidden, idx)
    assert not calls and served_calls == [(t, 5)]


def _bare_runner(tpu_runner, drafter):
    r = object.__new__(tpu_runner.TPUModelRunner)
    r.__dict__.update(_fused_post_bodies=None, drafter=drafter, model="model")
    return r


def test_fused_post_body_fns_swaps_only_the_verify_head(monkeypatch):
    from vllm_torchtpu.runner import tpu_runner

    class _Drafter:
        def fused_post_bodies(self):
            return ("ctx_kv", "folded")

    monkeypatch.setattr(tpu_runner, "DFlashProposer", _Drafter)
    head = mkb_head.MkbHead("op", torch.zeros(1, 1), frozenset({8}), 4)
    seen = []
    monkeypatch.setattr(
        tpu_runner.mkb_head_lib, "build", lambda model: seen.append(model) or head
    )
    r = _bare_runner(tpu_runner, _Drafter())
    bodies = tpu_runner.TPUModelRunner._fused_post_body_fns(r)
    assert seen == ["model"]
    assert isinstance(bodies[0], functools.partial)
    assert bodies[0].func is mkb_head.selected_logits
    assert bodies[0].args[0] is head
    served = tpu_runner._uncompiled(tpu_runner.TPUModelRunner.compute_selected_logits)
    assert bodies[0].args[1] is served or bodies[0].args[1] == served
    assert bodies[1] == tpu_runner._uncompiled(
        tpu_runner.TPUModelRunner.spec_gather_bonus_and_target_logits
    )
    assert bodies[2:] == ("ctx_kv", "folded")
    # built once: the traced bodies are fixed before the first trace
    assert tpu_runner.TPUModelRunner._fused_post_body_fns(r) is bodies
    assert len(seen) == 1


def test_fused_post_body_fns_keeps_the_served_head_when_off(monkeypatch):
    from vllm_torchtpu.runner import tpu_runner

    class _Drafter:
        def fused_post_bodies(self):
            return ("ctx_kv", "folded")

    monkeypatch.setattr(tpu_runner, "DFlashProposer", _Drafter)
    monkeypatch.setattr(tpu_runner.mkb_head_lib, "build", lambda model: None)
    r = _bare_runner(tpu_runner, _Drafter())
    bodies = tpu_runner.TPUModelRunner._fused_post_body_fns(r)
    assert not isinstance(bodies[0], functools.partial)
    assert bodies[0] == tpu_runner._uncompiled(
        tpu_runner.TPUModelRunner.compute_selected_logits
    )


# ---- the jax body's bits (Pallas interpret over 8 CPU devices) ----

N, H, VS = 8, 256, 400


def _jax_inputs(t, r, seed):
    jnp = pytest.importorskip("jax.numpy")
    rng = np.random.default_rng(seed)
    g = lambda *s: rng.standard_normal(s).astype(np.float32)  # noqa: E731
    normed = jnp.broadcast_to(jnp.asarray(g(1, t, H), jnp.bfloat16), (N, t, H))
    wf = g(N, VS, H)
    scale = np.maximum(np.abs(wf).max(axis=2, keepdims=True), 1e-30) / 448.0
    w = jnp.asarray(wf / scale).astype(jnp.float8_e4m3fn)
    ws = jnp.asarray(scale.reshape(N, 1, VS), jnp.float32)
    idx = jnp.asarray(rng.permutation(t)[:r], jnp.int32)
    return normed, w, ws, idx


@pytest.mark.parametrize("t, r", [(8, 8), (16, 16), (24, 24), (16, 5)])
@pytest.mark.parametrize("perturb", [None, "idx"])
def test_head_body_same_bits_as_the_served_head(t, r, perturb, monkeypatch):
    jax = pytest.importorskip("jax")
    from vllm_torchtpu.kernels import fp8_lm_head

    # The served kernel's vocab tile at the test's size (served 1792): XLA:CPU
    # accumulates differently per output width, so both sides use one tile
    # width, as on TPU (the body takes the served kernel's).
    monkeypatch.setattr(fp8_lm_head, "BLOCK_V", 128)
    mkb_head._parts.cache_clear()
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    import jax.numpy as jnp
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.kernels.experimental.mkb import head_stage as HS

    normed, w, ws, idx = _jax_inputs(t, r, seed=t + r)
    org = N * VS - 37
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    body = mkb_head.head_body(N, org, interpret=True)
    idx_mk = jnp.roll(idx, 1) if perturb == "idx" else idx

    def mkb(normed, w, ws):
        # the rank enters as data, as the armed all-reduce's rank tensor
        rank = jax.lax.axis_index("x").reshape(1, 1).astype(jnp.int32)
        return body(rank, idx_mk, normed[0], w[0], ws[0])[None]

    def ref(normed, w, ws):
        return HS.served_head(
            idx, normed[0], normed[0], None, w[0], ws[0], org_vocab=org,
            interpret=True, normed=normed[0],
        )[None]

    def run(fn):
        f = jax.jit(jax.shard_map(fn, mesh=mesh, in_specs=(P("x"),) * 3,
                                  out_specs=P("x"), check_vma=False))
        return np.asarray(jax.lax.bitcast_convert_type(f(normed, w, ws), jnp.uint16))

    got, want = run(mkb), run(ref)
    assert got.shape == (N, r, org)
    if perturb is None:
        np.testing.assert_array_equal(got, want)
    else:  # fault control: a row-order slip is caught
        assert (got != want).mean() > 0.1
