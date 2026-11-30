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
"""TPU_MINIMAX_M3_MSA_PREFILL_K16 on the head-parallel prefill call shape of
test_msa_prefill_k1 (K1=1 on), interpret mode.

- unset / "0": the K1 kernel bit for bit;
- "rls": page words read through a 2D view (no relayout): same values, bit
  for bit;
- "pw" (+ c / u / rls): pages in a loop of chunks up to the group's count:
  same -inf pattern, close to the incumbent, single- and multi-group tiles,
  cached or streamed."""

import os

import jax
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse

from test_msa_prefill_k1 import make, oracle, run  # noqa: E402

ENV = msa_attention_lse.K16_ENV


@pytest.fixture
def served(monkeypatch):
    monkeypatch.setattr(msa_attention_lse, "MAX_FREE", True)
    monkeypatch.setattr(msa_attention_lse, "MXU_MASK", True)
    monkeypatch.setenv(msa_attention_lse.K1_ENV, "1")
    monkeypatch.delenv(ENV, raising=False)
    jax.clear_caches()

    def set_k16(spec):
        if spec is None:
            monkeypatch.delenv(ENV, raising=False)
        else:
            monkeypatch.setenv(ENV, spec)
        jax.clear_caches()

    yield set_k16
    jax.clear_caches()


def test_levers_parse(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    assert msa_attention_lse.k16_levers() == frozenset()
    assert msa_attention_lse.k16_levers("0") == frozenset()
    assert msa_attention_lse.k16_levers("1") == {"k16", "k16:rls", "k16:one", "k16:k2560"}
    assert msa_attention_lse.k16_levers("pw+c4+u2") == {"k16", "k16:pw", "k16:c4", "k16:u2"}
    with pytest.raises(ValueError):
        msa_attention_lse.k16_levers("pw+bogus")


def _same(a, b):
    return a[0].tobytes() == b[0].tobytes() and a[1].tobytes() == b[1].tobytes()


def test_pc_page_cache_calls_only(monkeypatch):
    monkeypatch.setenv(ENV, "rls+one+k2560+pc")
    on = {"k16", "k16:rls", "k16:one", "k16:k2560", "k16:pc"}
    assert msa_attention_lse._call_k16_levers(True, 2560) == on
    assert msa_attention_lse._call_k16_levers(True, 0) == frozenset()
    assert msa_attention_lse._call_k16_levers(False, 2560) == frozenset()
    monkeypatch.setenv(ENV, "1+pc")
    assert msa_attention_lse._call_k16_levers(True, 2560) == on
    monkeypatch.setenv(ENV, "1")
    assert msa_attention_lse._call_k16_levers(True, 0) == {
        "k16", "k16:rls", "k16:one", "k16:k2560"
    }


def test_off_and_rls_bitwise(served):
    args, sc = make(64, 0)
    served(None)
    base = run(args, sc)
    served("0")
    assert _same(base, run(args, sc))
    served("rls")
    assert _same(base, run(args, sc))
    served("rl2")
    assert _same(base, run(args, sc))
    served("rls+one")
    assert _same(base, run(args, sc))


def test_one_multi_group_bitwise(served):
    args, sc = make(64, 3, union=100, pool=160)
    served(None)
    base = run(args, sc, 256)
    served("one")
    assert _same(base, run(args, sc, 256))


def test_hp_widths(monkeypatch):
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads

    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_HP_PREFILL_CONFIG", "8:64::1024")
    monkeypatch.setenv(msa_attention_lse.K1_ENV, "1")
    monkeypatch.setenv(ENV, "rls+one+w4")
    assert msa_dcp_heads.hp_prefill_kernel_kwargs()["step_widths"] == tuple(range(4, 64, 4))
    monkeypatch.setenv(ENV, "rls")
    assert msa_dcp_heads.hp_prefill_kernel_kwargs()["step_widths"] == msa_attention_lse.K1_HP_WIDTHS
    assert msa_dcp_heads.hp_prefill_kernel_kwargs()["page_cache_slots"] == 1024
    monkeypatch.setenv(ENV, "1")
    assert msa_dcp_heads.hp_prefill_kernel_kwargs()["page_cache_slots"] == 2560


def _close(new, base, ora):
    fin = np.isfinite(base[1])
    assert np.array_equal(fin, np.isfinite(new[1]))
    assert np.isfinite(new[0]).all()
    rel = np.sqrt(np.mean((new[0] - base[0]) ** 2)) / np.sqrt(np.mean(base[0] ** 2))
    assert rel < 3e-3, rel
    assert np.max(np.abs(new[1][fin] - base[1][fin])) < 1e-3

    def to_oracle(x):
        return np.sqrt(np.mean((x[0] - ora[0]) ** 2)) / np.sqrt(np.mean(ora[0] ** 2))

    assert to_oracle(new) < 1.2 * to_oracle(base) + 1e-3


@pytest.mark.parametrize(
    "spec,union,pool,slots",
    [
        ("pw+c8+rls", 48, 96, 128),  # single-group tiles, cached
        ("pw+c4+u2", 48, 96, 16),  # streamed (too few cache slots)
        ("pw+c2+rls", 100, 160, 256),  # two groups a tile (carried state)
        ("pw+pp+c4+rls", 100, 160, 256),  # pipelined loop, two groups
        ("rls+pv1+a2", 100, 160, 256),
    ],
)
def test_pw_close(served, spec, union, pool, slots):
    args, sc = make(64, 2, union=union, pool=pool)
    served(None)
    base = run(args, sc, slots)
    served(spec)
    new = run(args, sc, slots)
    _close(new, base, oracle(args, sc))


def test_streamed_prefetch_bitwise(served):
    args, sc = make(64, 5)
    served(None)
    base = run(args, sc, 16)  # 16 slots: the call streams
    served("rls+one+r4")
    assert _same(base, run(args, sc, 16))
