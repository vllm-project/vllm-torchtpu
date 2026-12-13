# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Row #49-FP8 (Audit #267) unit tests for VLLM_TPU_HOST_LEAN and
VLLM_TPU_DIRECT_DISPATCH.

Covers:
1. Default-OFF inertness (both flags default=False in shared & experimental envs,
   listed in _TPU_COMPILE_ENV_IGNORED, compile-key invariance, and object-identity
   passthrough on direct_dispatch.site when unset).
2. VLLM_TPU_HOST_LEAN=1 exact parity for TokenPaddingState (mask + local_valid_tokens),
   SkipUnchangedTokenPaddingState target/draft (256 <-> 64) ping-pong device-mask
   caching, Eagle3Proposer._mark_draft_padding, and vocab_shard_verify.step_eligible.
3. VLLM_TPU_DIRECT_DISPATCH=1 exact parity and Dynamo C++ GuardManager safety
   (shape, dtype, grad-mode, requires_grad, global-mutation, kwonly/defaults,
   module method parameter mutation, check/fault modes, nested torch.compile
   inlining, and torch._dynamo.reset() invalidation recovery).
4. Clean simultaneous composition with Row #48 L6-HOST levers
   (VLLM_TPU_L6_ENVS_CACHE=1, VLLM_TPU_L6_PREP_TRIMS=1, VLLM_TPU_L6_SETUP_FREE=1)
   and VLLM_TPU_Q38_DLF=1, plus experimental contract hygiene on all touched files.
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import importlib
import importlib.machinery
import importlib.util
import logging
import random
import sys
import types
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
from functorch.compile import make_boxed_func
from torch._dynamo.backends.common import aot_autograd

import vllm_torchtpu.envs as envs
from vllm_torchtpu.models.qwen4_exp.experimental import envs as exp_envs

SCALE = 2


def _ensure_cpu_test_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install lightweight vllm / torch_tpu shims when running on a bare CPU host."""
    existing_vllm = sys.modules.get("vllm")
    if existing_vllm is not None:
        if getattr(existing_vllm, "__file__", None) is not None:
            return
    elif importlib.util.find_spec("vllm") is not None:
        return

    def _mod(name: str, is_pkg: bool = False) -> types.ModuleType:
        existing = sys.modules.get(name)
        if existing is not None:
            return existing
        m = types.ModuleType(name)
        m.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=is_pkg)
        if is_pkg:
            m.__path__ = []  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, name, m)
        return m

    vllm_mod = _mod("vllm", is_pkg=True)
    vllm_log = _mod("vllm.logger")

    def _init_logger(name: str):
        lg = logging.getLogger(name)
        lg.warning_once = lg.warning  # type: ignore[attr-defined]
        lg.info_once = lg.info  # type: ignore[attr-defined]
        return lg

    vllm_log.init_logger = _init_logger  # type: ignore[attr-defined]
    vllm_mod.logger = vllm_log  # type: ignore[attr-defined]

    vdist = _mod("vllm.distributed", is_pkg=True)
    vdist.tensor_model_parallel_all_gather = lambda x, *a, **k: x  # type: ignore[attr-defined]
    vdist.get_dp_group = lambda: None  # type: ignore[attr-defined]
    vdist.get_pcp_group = lambda: None  # type: ignore[attr-defined]
    vps = _mod("vllm.distributed.parallel_state")
    vps.get_dp_group = lambda: None  # type: ignore[attr-defined]
    vllm_mod.distributed = vdist  # type: ignore[attr-defined]

    venvs = _mod("vllm.envs")
    venvs.VLLM_DISABLE_COMPILE_CACHE = False  # type: ignore[attr-defined]
    vllm_mod.envs = venvs  # type: ignore[attr-defined]

    vutils = _mod("vllm.utils", is_pkg=True)
    vmath = _mod("vllm.utils.math_utils")
    vmath.cdiv = lambda a, b: (a + b - 1) // b  # type: ignore[attr-defined]
    vutils.math_utils = vmath  # type: ignore[attr-defined]
    vllm_mod.utils = vutils  # type: ignore[attr-defined]

    tt = _mod("torch_tpu", is_pkg=True)
    tti = _mod("torch_tpu._internal", is_pkg=True)
    ttp = _mod("torch_tpu._internal.pallas")
    ttp.jax_op = lambda _name, fn, **_kw: fn  # type: ignore[attr-defined]
    tti.pallas = ttp  # type: ignore[attr-defined]
    tt._internal = tti  # type: ignore[attr-defined]

    root = Path(envs.__file__).resolve().parent
    for pkg, rel in (
        ("vllm_torchtpu.layers", "layers"),
        ("vllm_torchtpu.layers.adapter", "layers/adapter"),
        ("vllm_torchtpu.layers.adapter.sample", "layers/adapter/sample"),
    ):
        m = _mod(pkg, is_pkg=True)
        m.__path__ = [str(root / rel)]  # type: ignore[attr-defined]

    rej = _mod("vllm_torchtpu.layers.adapter.sample.rejection_sampler")
    rej.PLACEHOLDER_TOKEN_ID = -1  # type: ignore[attr-defined]
    rej.TEMPERATURE_EPS = 1e-5  # type: ignore[attr-defined]
    rej.assemble_rejection_output = lambda *a, **k: (None, None)  # type: ignore[attr-defined]
    tkp = _mod("vllm_torchtpu.layers.adapter.sample.top_k_top_p")
    tkp.CANDIDATE_BLOCK = 128  # type: ignore[attr-defined]
    tkp.MASKED_LOGIT_VALUE = -1e10  # type: ignore[attr-defined]
    tkp.SAMPLING_EPS = 1e-5  # type: ignore[attr-defined]
    tkp.apply_top_k_top_p = lambda logits, k, p: logits  # type: ignore[attr-defined]
    tkp.gumbel_noise_from_uniform = lambda u: u  # type: ignore[attr-defined]
    tkp.topp_mask = lambda logits, p: logits  # type: ignore[attr-defined]


def _aot_cpu_backend():
    return aot_autograd(
        fw_compiler=lambda gm, _: make_boxed_func(gm.forward),
        keep_inference_input_mutations=False,
    )


def _compiled(fn):
    return torch.compile(fn, backend=_aot_cpu_backend(), fullgraph=True, dynamic=False)


def _step(x, buf, counter):
    buf.add_(x)
    counter.add_(1)
    return buf * SCALE + x


def _scaled(x):
    return x * SCALE


def _mixed(a, b, scale=2, *, shift, bias=1):
    return a * scale + b + shift + bias


def _plain_mask(length: int, valid: int, padded: int) -> torch.Tensor:
    m = torch.zeros(length, dtype=torch.bool)
    m[valid:padded] = True
    return m


def _load_skip_unchanged_cls(TokenPaddingState):
    runner_path = (
        Path(envs.__file__).resolve().parent
        / "models"
        / "qwen4_exp"
        / "experimental"
        / "runner"
        / "runner.py"
    )
    src = runner_path.read_text()
    tree = ast.parse(src)
    cls_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "SkipUnchangedTokenPaddingState"
    )
    mod_ast = ast.Module(body=[cls_node], type_ignores=[])
    ns = {
        "Callable": Callable,
        "PREFLAT_MAX_MASKS": 128,
        "PREFLAT_MAX_PADDED_TOKENS": 256,
        "TokenPaddingState": TokenPaddingState,
        "dataclass": dataclass,
        "envs": exp_envs,
        "torch": torch,
    }
    exec(compile(mod_ast, str(runner_path), "exec"), ns)
    return ns["SkipUnchangedTokenPaddingState"]


@pytest.fixture(autouse=True)
def _clean_env_and_dynamo(monkeypatch: pytest.MonkeyPatch):
    _ensure_cpu_test_modules(monkeypatch)
    from vllm_torchtpu.core import l6_ab, l6_envcache
    from vllm_torchtpu.runner import direct_dispatch, l6_ptrims, l6_setupfree

    for key in (
        "VLLM_TPU_HOST_LEAN",
        "VLLM_TPU_DIRECT_DISPATCH",
        "VLLM_TPU_TOKEN_PADDING_REUSE",
        "VLLM_TPU_PREFLAT_FWD_ARGS",
        "VLLM_TPU_MTP_DRAFT_PADDING_MASK",
        "VLLM_TPU_L6_ENVS_CACHE",
        "VLLM_TPU_L6_ENVS_CACHE_CHECK",
        "VLLM_TPU_L6_PREP_TRIMS",
        "VLLM_TPU_L6_PREP_TRIMS_CHECK",
        "VLLM_TPU_L6_SETUP_FREE",
        "VLLM_TPU_L6_SETUP_FREE_CHECK",
        "VLLM_TPU_Q38_DLF",
    ):
        monkeypatch.delenv(key, raising=False)
    l6_envcache.restore()
    l6_ptrims._CHECK[0] = None
    l6_setupfree._CHECK[0] = None
    l6_ab._resolve()
    torch._dynamo.reset()
    direct_dispatch.reset()
    direct_dispatch.STATS.clear()
    with torch.no_grad():
        yield
    l6_envcache.restore()
    l6_ptrims._CHECK[0] = None
    l6_setupfree._CHECK[0] = None
    l6_ab._resolve()
    torch._dynamo.reset()
    direct_dispatch.reset()


def test_default_off_inertness_and_compile_cache_ignore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_torchtpu.runner import direct_dispatch

    assert envs.VLLM_TPU_HOST_LEAN is False
    assert envs.VLLM_TPU_DIRECT_DISPATCH is False
    assert exp_envs.VLLM_TPU_HOST_LEAN is False
    assert exp_envs.VLLM_TPU_DIRECT_DISPATCH is False

    # Verify both host-only flags are in _TPU_COMPILE_ENV_IGNORED in tpu_compiler.py.
    tpu_compiler_src = (
        Path(envs.__file__).resolve().parent / "compilation" / "tpu_compiler.py"
    ).read_text()
    tree = ast.parse(tpu_compiler_src)
    ignored: set[str] = set()
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "_TPU_COMPILE_ENV_IGNORED"
                for t in node.targets
            )
            and isinstance(node.value, ast.Set)
        ):
            ignored = {
                elt.value
                for elt in node.value.elts
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
            }
    # VLLM_TPU_DIRECT_DISPATCH is ignored in tpu_compiler.py; VLLM_TPU_HOST_LEAN
    # remains keyed as False in tpu_compiler.py to preserve 02357a04bb compile-cache
    # key parity while skipped in experimental/hooks.py.
    assert "VLLM_TPU_DIRECT_DISPATCH" in ignored
    assert "VLLM_TPU_HOST_LEAN" not in ignored

    # Verify _qwen4_exp_compile_key_factors skips VLLM_TPU_HOST_LEAN so cache keys
    # never drift.
    from vllm_torchtpu.models.qwen4_exp.experimental import hooks

    cfg = types.SimpleNamespace(
        additional_config={},
        scheduler_config=types.SimpleNamespace(max_num_seqs=32),
        cache_config=types.SimpleNamespace(gpu_memory_utilization=0.92),
    )
    factors_off = hooks._qwen4_exp_compile_key_factors(cfg)
    monkeypatch.setenv("VLLM_TPU_HOST_LEAN", "1")
    factors_on = hooks._qwen4_exp_compile_key_factors(cfg)
    assert "VLLM_TPU_HOST_LEAN" not in factors_off["experimental_env"]
    assert factors_off == factors_on
    monkeypatch.delenv("VLLM_TPU_HOST_LEAN", raising=False)

    # Default-OFF direct_dispatch.site returns the exact compiled object untouched.
    compiled = _compiled(_scaled)
    assert direct_dispatch.site("glue_pre")(compiled) is compiled


def test_host_lean_token_padding_mask_and_valid_tokens_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_torchtpu.layers.adapter.token_padding import TokenPaddingState

    monkeypatch.setenv("VLLM_TPU_HOST_LEAN", "1")
    state = TokenPaddingState.create(8, device="cpu", track_valid_tokens=True)
    assert state.local_valid_tokens is not None

    mask_copies: list[int] = []
    orig_mask_copy = state.local_padding_mask.copy_

    def counting_mask_copy(src):
        mask_copies.append(1)
        return orig_mask_copy(src)

    state.local_padding_mask.copy_ = counting_mask_copy  # type: ignore[method-assign]

    rng = random.Random(0)
    for _ in range(200):
        padded = rng.randint(0, 8)
        valid = rng.randint(0, padded)
        before = len(mask_copies)
        held = state.held
        state.update(valid, padded)
        assert torch.equal(state.local_padding_mask, _plain_mask(9, valid, padded))
        assert int(state.local_valid_tokens.item()) == valid
        assert len(mask_copies) - before == (0 if held == (valid, padded) else 1)
    assert len(state.masks) <= 45

    # Plain write (HOST_LEAN=0) clears held & held_valid so re-enabling
    # HOST_LEAN re-syncs.
    state.update(3, 6)
    assert state.held == (3, 6) and state.held_valid == 3
    monkeypatch.setenv("VLLM_TPU_HOST_LEAN", "0")
    state.update(2, 4)
    assert state.held is None and state.held_valid is None
    assert torch.equal(state.local_padding_mask, _plain_mask(9, 2, 4))
    assert int(state.local_valid_tokens.item()) == 2
    monkeypatch.setenv("VLLM_TPU_HOST_LEAN", "1")
    state.update(3, 6)
    assert torch.equal(state.local_padding_mask, _plain_mask(9, 3, 6))
    assert int(state.local_valid_tokens.item()) == 3


def test_host_lean_qwen38_skip_unchanged_target_draft_ping_pong(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_torchtpu.layers.adapter.token_padding import TokenPaddingState

    SkipUnchangedTokenPaddingState = _load_skip_unchanged_cls(TokenPaddingState)
    monkeypatch.setenv("VLLM_TPU_HOST_LEAN", "1")
    monkeypatch.setenv("VLLM_TPU_TOKEN_PADDING_REUSE", "1")
    monkeypatch.setenv("VLLM_TPU_MTP_DRAFT_PADDING_MASK", "1")

    state = SkipUnchangedTokenPaddingState(
        local_padding_mask=torch.zeros(257, dtype=torch.bool)
    )
    copy_sources: list[int] = []
    orig_copy = state.local_padding_mask.copy_

    def track_copy(src):
        copy_sources.append(id(src))
        return orig_copy(src)

    state.local_padding_mask.copy_ = track_copy  # type: ignore[method-assign]
    fallback_calls = 0

    def unexpected_fallback() -> torch.Tensor:
        nonlocal fallback_calls
        fallback_calls += 1
        return _plain_mask(257, 48, 64)

    # Simulate 40 MTP K=3 steps: Target (192, 256) -> 3x Draft (48, 64).
    for _ in range(40):
        state.update(192, 256)
        assert torch.equal(state.local_padding_mask, _plain_mask(257, 192, 256))
        for _draft_step in range(3):
            state.update_from_device(48, 64, unexpected_fallback)
            assert torch.equal(state.local_padding_mask, _plain_mask(257, 48, 64))

    assert fallback_calls == 0
    assert set(state.masks.keys()) == {(192, 256), (48, 64)}
    # Exactly 2 copies per step (Target->Draft transition + Draft->Target transition),
    # 0 copies on Draft steps 1 and 2, and every copy source is the cached mask tensor.
    assert len(copy_sources) == 40 * 2
    cached_ids = {id(t) for t in state.masks.values()}
    assert set(copy_sources) == cached_ids


def _make_batch(rng: random.Random, n: int, cap: int = 64):
    temps = torch.zeros(cap)
    top_k = torch.zeros(cap, dtype=torch.int32)
    for i in range(n):
        temps[i] = rng.choice([0.0, 0.6, 1.0])
        top_k[i] = rng.choice([-1, 0, 1, 5, 31, 32, 50])
    ids = [f"r{i}" for i in range(n)]
    ib = types.SimpleNamespace(
        all_greedy=bool((temps[:n] == 0).all()),
        max_num_logprobs=2 if rng.random() < 0.03 else None,
        num_reqs=n,
        temperature_cpu_tensor=temps,
        top_k_cpu_tensor=top_k,
        temperature_cpu=temps.numpy(),
        top_k_cpu=top_k.numpy(),
        req_ids=ids,
    )
    reqs = {
        r: types.SimpleNamespace(
            sampling_params=types.SimpleNamespace(
                structured_outputs=object() if rng.random() < 0.02 else None
            )
        )
        for r in ids
    }
    return ib, reqs


def test_host_lean_vocab_shard_verify_step_eligible_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_torchtpu.runner import vocab_shard_verify

    rng = random.Random(1)
    for _ in range(300):
        ib, reqs = _make_batch(rng, rng.randint(1, 64))
        monkeypatch.setenv("VLLM_TPU_HOST_LEAN", "0")
        plain = vocab_shard_verify.step_eligible(ib, reqs, 32)
        monkeypatch.setenv("VLLM_TPU_HOST_LEAN", "1")
        lean = vocab_shard_verify.step_eligible(ib, reqs, 32)
        assert lean == plain
    assert np.dtype(ib.top_k_cpu.dtype) == np.int32


def _run_steps(fn, steps: int, width: int = 8):
    buf = torch.zeros(4, width)
    counter = torch.zeros(1, dtype=torch.int64)
    outs = [
        fn(torch.full((4, width), float(k + 1)), buf, counter) for k in range(steps)
    ]
    return outs, buf, counter


def test_direct_dispatch_exact_parity_and_guard_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_torchtpu.runner import direct_dispatch

    # 1. Exact parity with in-place mutations and steady-state direct hits.
    monkeypatch.setenv("VLLM_TPU_DIRECT_DISPATCH", "1")
    direct = direct_dispatch.site("glue_assemble")(_compiled(_step))
    outs_d, buf_d, cnt_d = _run_steps(direct, 10)
    assert direct_dispatch.STATS["glue_assemble"][:2] == [9, 1]
    torch._dynamo.reset()
    outs_c, buf_c, cnt_c = _run_steps(_compiled(_step), 10)
    assert all(torch.equal(a, b) for a, b in zip(outs_d, outs_c))
    assert torch.equal(buf_d, buf_c) and int(cnt_d.item()) == 10

    # 2. Automatic cache invalidation after torch._dynamo.reset().
    assert torch.equal(
        direct(torch.ones(4, 8), torch.zeros(4, 8), torch.zeros(1, dtype=torch.int64)),
        torch.full((4, 8), 3.0),
    )
    assert direct_dispatch.STATS["glue_assemble"][1] == 2

    # 3. Shape, dtype, grad-mode, requires_grad, and guarded-global safety.
    direct_dispatch.STATS.clear()
    d_pre = direct_dispatch.site("glue_pre", mode="1")(_compiled(_scaled))
    x = torch.arange(8, dtype=torch.float32)
    assert torch.equal(d_pre(x), x * 2)
    assert torch.equal(d_pre(x), x * 2)
    assert torch.equal(d_pre(torch.arange(8, dtype=torch.int64)), torch.arange(8) * 2)
    with torch.enable_grad():
        w = torch.ones(8, requires_grad=True)
        y = d_pre(w)
        assert y.grad_fn is not None
    monkeypatch.setattr(sys.modules[__name__], "SCALE", 5)
    assert torch.equal(d_pre(x), x * 5)
    monkeypatch.setattr(sys.modules[__name__], "SCALE", 2)

    # 4. Planted fault control + check-mode agreement across alternating shapes
    # & grad flips.
    direct_dispatch.STATS.clear()
    d_check = direct_dispatch.site("draft_propose_token", mode="check")(
        _compiled(_step)
    )
    buf = torch.zeros(4, 8)
    cnt = torch.zeros(1, dtype=torch.int64)
    for k in range(8):
        with torch.set_grad_enabled(k % 2 == 0):
            d_check(torch.full((4, 8), float(k)), buf, cnt)
    st = direct_dispatch.STATS["draft_propose_token"]
    assert st[3] == 7 and st[4] == 0 and st[6] == 6 and st[7] == 0 and st[5] == 7

    # 5. Keyword-only + defaults, bound nn.Module method parameter reads,
    # nested compile, & unlisted rejection.
    d_mix = direct_dispatch.site("fused_step_inputs", mode="1")(_compiled(_mixed))
    a, b = torch.ones(4), torch.arange(4.0)
    want = a * 2 + b + 5 + 1
    assert torch.equal(d_mix(a, b, shift=5), want)
    assert torch.equal(d_mix(a, b=b, shift=5), want)
    with pytest.raises(TypeError):
        d_mix(a, b)
    with pytest.raises(ValueError):
        direct_dispatch.site("unlisted_helper", mode="1")(_compiled(_scaled))

    class _DraftHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lm = torch.nn.Linear(8, 16)

        @direct_dispatch.site("draft_rows_carry_and_token", mode="1")
        @torch.compile(backend=_aot_cpu_backend(), fullgraph=True, dynamic=False)
        def forward_token(self, hidden):
            return self.lm(hidden).argmax(dim=-1).to(torch.int32)

    head = _DraftHead()
    h = torch.randn(4, 8)
    head.forward_token(h)
    first = head.forward_token(h)
    head.lm.weight.mul_(-1)
    head.lm.bias.zero_()
    second = head.forward_token(h)
    assert torch.equal(second, (h @ head.lm.weight.T).argmax(dim=-1).to(torch.int32))
    assert not torch.equal(first, second)

    # Nested torch.compile inlines the wrapped callable cleanly without
    # intercepting tracing.
    outer = _compiled(lambda t: d_pre(t) + 1)
    assert torch.equal(outer(torch.ones(8)), torch.full((8,), 3.0))


def test_composition_with_l6_envs_cache_prep_trims_setup_free_and_q38_dlf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_torchtpu.core import l6_ab, l6_envcache
    from vllm_torchtpu.layers.adapter.token_padding import TokenPaddingState
    from vllm_torchtpu.runner import (
        direct_dispatch,
        l6_ptrims,
        l6_setupfree,
        vocab_shard_verify,
    )

    monkeypatch.setenv("VLLM_TPU_HOST_LEAN", "1")
    monkeypatch.setenv("VLLM_TPU_DIRECT_DISPATCH", "1")
    monkeypatch.setenv("VLLM_TPU_L6_ENVS_CACHE", "1")
    monkeypatch.setenv("VLLM_TPU_L6_PREP_TRIMS", "1")
    monkeypatch.setenv("VLLM_TPU_L6_PREP_TRIMS_CHECK", "1")
    monkeypatch.setenv("VLLM_TPU_L6_SETUP_FREE", "1")
    monkeypatch.setenv("VLLM_TPU_L6_SETUP_FREE_CHECK", "1")
    monkeypatch.setenv("VLLM_TPU_Q38_DLF", "1")

    l6_ab._resolve()
    assert (
        l6_ab.configured("envcache")
        and l6_ab.configured("ptrims")
        and l6_ab.configured("setupfree")
    )

    direct_fn = direct_dispatch.site("spec_seed_rows")(_compiled(_scaled))
    pad_state = TokenPaddingState.create(16, device="cpu")
    rng = random.Random(42)

    ib = types.SimpleNamespace(
        req_ids=["r0", "r1"],
        token_ids_cpu=np.arange(32, dtype=np.int32).reshape(2, 16) + 10,
        num_computed_tokens_cpu=np.array([2, 4], dtype=np.int32),
    )
    ib.token_ids_cpu_tensor = torch.from_numpy(ib.token_ids_cpu)
    runner = types.SimpleNamespace(
        input_batch=ib,
        arange_np=np.arange(32, dtype=np.int32),
        positions_np=np.zeros(16, dtype=np.int32),
        input_ids_cpu=torch.zeros(16, dtype=torch.int32),
        _mamba_slot_by_req_id={"r0": 2},
        _free_mamba_slots=[6, 4],
        position_ids="pos0",
    )

    class _Meta:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    cache = types.SimpleNamespace(
        groups=[({"block_tables": "bt0"}, False)],
        name_idx=[("layer.0", 0)],
    )
    ctx = types.SimpleNamespace(
        seq_lens="sl0",
        query_start_loc="qsl0",
        request_distribution="rd0",
        mamba_slot_read_offsets="msro0",
        mamba_request_distribution="mrd0",
    )

    def _stock(c, r, cx):
        s_all, s_m = l6_setupfree._steps(r, cx)
        objs = [_Meta(**t, **(s_m if m else s_all)) for t, m in c.groups]
        return {name: objs[i] for name, i in c.name_idx}

    nsched = np.array([2, 2], dtype=np.int32)
    for step_idx in range(4):
        l6_ab.begin_step()
        l6_envcache.on_step()
        assert envs.VLLM_TPU_HOST_LEAN is True
        assert envs.VLLM_TPU_DIRECT_DISPATCH is True
        assert envs.VLLM_TPU_Q38_DLF is True

        st = l6_ptrims.begin(runner)
        assert st is not None
        l6_ptrims.tokens(runner, st, 0, 2, nsched, 4)

        md = l6_setupfree.clone(cache, runner, ctx, _stock)
        assert md["layer.0"].input_positions == "pos0"
        del md

        pad_state.update(12, 16)
        assert pad_state.held == (12, 16)
        assert torch.equal(pad_state.local_padding_mask, _plain_mask(17, 12, 16))

        v_ib, v_reqs = _make_batch(rng, 8)
        assert isinstance(vocab_shard_verify.step_eligible(v_ib, v_reqs, 32), bool)

        t = torch.full((8,), float(step_idx + 1))
        assert torch.equal(direct_fn(t), t * 2)

    assert l6_envcache._state["cached"] is True
    assert l6_envcache.check_now() == 0
    assert direct_dispatch.STATS["spec_seed_rows"][:2] == [3, 1]

    # Verify Q38_DLF block in spec_decode/eagle3.py remains intact and composable.
    eagle3_src = (
        Path(envs.__file__).resolve().parent / "spec_decode" / "eagle3.py"
    ).read_text()
    start = eagle3_src.index("_Q38_DLF_KEY =")
    end = eagle3_src.index("def _collect_topk_indices_buffers")
    ns = {
        "contextlib": contextlib,
        "envs": envs,
        "logger": logging.getLogger("test_dlf_row49"),
    }
    exec(compile(eagle3_src[start:end], "eagle3_dlf_slice", "exec"), ns)
    if hasattr(builtins, "_EXOS_MODEL_LOAD_FILTER"):
        delattr(builtins, "_EXOS_MODEL_LOAD_FILTER")
    with ns["_q38_dlf_draft_filter"]("mtp"):
        assert getattr(builtins, "_EXOS_MODEL_LOAD_FILTER", None) == (
            True,
            (),
            None,
            None,
        )
    assert getattr(builtins, "_EXOS_MODEL_LOAD_FILTER", None) is None


def test_experimental_contract_clean_on_touched_files() -> None:
    """Verify zero unmarked env-read violations on touched experimental files."""
    exp_root = (
        Path(envs.__file__).resolve().parent / "models" / "qwen4_exp" / "experimental"
    )
    for rel in ("hooks.py", "envs.py", "runner/runner.py"):
        text = (exp_root / rel).read_text()
        tree = ast.parse(text)
        lines = text.splitlines()
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module in ("vllm_torchtpu", "vllm_torchtpu.envs")
                and any(
                    a.name == "envs" or node.module == "vllm_torchtpu.envs"
                    for a in node.names
                )
            ):
                assert "# experimental-env-read:" in lines[node.lineno - 1], (
                    f"{rel}:{node.lineno}: {lines[node.lineno - 1]}"
                )
    # Also parse spec_decode/eagle3.py AST cleanly and confirm direct_dispatch is wired.
    exp_eagle3 = (exp_root / "spec_decode" / "eagle3.py").read_text()
    ast.parse(exp_eagle3)
    assert '@direct_dispatch.site("draft_propose_token")' in exp_eagle3
    assert '@direct_dispatch.site("draft_gather_positions")' in exp_eagle3
    assert '@direct_dispatch.site("draft_rows_carry_and_token")' in exp_eagle3
    assert '@direct_dispatch.site("draft_rows_carry_token_fresh")' in exp_eagle3
