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
"""Pipeline prefill fill levers: the ring's extra steps in flight
(pp_ring_extra_steps), the long-prompt admission cap (pp_max_long_running /
pp_long_prompt_tokens), and the scheduling of a long prompt's chunks while
its earlier chunks are still in flight."""

import os

import pytest

from tests.core import test_prefill_spacing_srpt as srpt
from tests.distributed.test_raiden_minimax_pipeline import _plan_config
from vllm_torchtpu.distributed import pp_push, pp_ring
from vllm_torchtpu.models.minimax_m3.experimental import pp as mm_pp
from vllm_torchtpu.platforms import pp_validation

FILL = "agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-fill"
BASE = "agentx-disagg-prefill-r1-c-r5-pp8-s1-pv"


@pytest.mark.parametrize(
    ("profile", "pp", "extra", "cap"),
    (
        (FILL, 8, 2, (1, 8192)),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18", 8, 2, (1, 8192)),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18x6", 8, 6, (1, 8192)),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18k", 8, 6, (1, 8192)),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kpo8", 8, 6, (1, 8192)),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx", 8, 6, (1, 8192)),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-nra", 8, 6, (1, 8192)),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-rw4", 8, 6, (1, 8192)),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd", 8, 6, (1, 8192)),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs", 8, 6, (1, 8192)),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs16", 8, 6, (1, 8192)),
        (BASE, 8, 0, (0, 0)),
        (FILL, 1, 0, (0, 0)),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-x6", 8, 6, (0, 0)),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-ml1", 8, 0, (1, 8192)),
        (None, 8, 0, (0, 0)),
    ),
)
def test_knobs_by_profile(profile, pp, extra, cap):
    cfg = _plan_config(profile=profile, pp=pp)
    assert mm_pp.ring_extra_steps(cfg) == extra
    assert pp_validation.pp_ring_extra_steps(cfg) == extra
    assert pp_validation.prefill_long_prompt_cap(cfg) == cap


def test_unregistered_model_keeps_defaults():
    cfg = _plan_config(profile=FILL)
    cfg.model_config.architectures = ["SomeOtherModel"]
    assert pp_validation.pp_ring_extra_steps(cfg) == 0
    assert pp_validation.prefill_long_prompt_cap(cfg) == (0, 0)


def test_ring_extra_steps_follow_the_plan(monkeypatch):
    monkeypatch.setattr(pp_push, "_configured_extra_steps", None)
    assert pp_push.ring_extra_steps(8, _plan_config(profile=FILL)) == 2
    # fixed for the process: later calls (with or without a config) agree
    assert pp_push.ring_extra_steps(8) == 2
    assert pp_push.ring_extra_steps(8, _plan_config(profile=BASE)) == 2
    assert pp_ring.ring_receives_posted(8, 16) == 8 + 2
    assert pp_ring.ring_receives_posted(8, 16, extra=6) == 8 + 6


def test_ring_extra_steps_default_without_knob(monkeypatch):
    monkeypatch.setattr(pp_push, "_configured_extra_steps", None)
    assert pp_push.ring_extra_steps(8, _plan_config(profile=BASE)) == 4
    assert pp_push.ring_extra_steps(8) == 4
    monkeypatch.setattr(pp_push, "_configured_extra_steps", None)
    assert pp_push.ring_extra_steps(4) == 2


class _Env:
    def setenv(self, key, value):
        os.environ[key] = value


@pytest.fixture
def sched(monkeypatch, model_config):
    def build(cap=0, tokens=0, srpt_on=True, budget=64, threshold=None):
        monkeypatch.setattr(
            pp_validation, "prefill_long_prompt_cap", lambda _cfg: (cap, tokens)
        )
        return srpt._build(
            model_config,
            monkeypatch,
            srpt=srpt_on,
            sync=True,
            num_blocks=1024,
            max_num_seqs=16,
            max_num_batched_tokens=budget,
            long_prefill_token_threshold=threshold or budget,
        )

    return build


model_config = srpt.model_config


def _schedule(s, steps):
    return [dict(s.schedule().num_scheduled_tokens) for _ in range(steps)]


def test_next_chunk_scheduled_while_earlier_chunks_in_flight(sched):
    """A long prompt's chunks go out in consecutive steps with no output in
    between (the engine keeps up to stages + extra steps in flight), each
    chunk at the position after the previous one."""
    s, h = sched()
    s.add_request(srpt._req("a", 640, h, 1, srpt.T0))
    steps = _schedule(s, 10)
    assert steps == [{"a": 64}] * 10
    assert s.requests["a"].num_computed_tokens == 640


def test_chunk_order_per_request(sched):
    """Each request's chunks are emitted in token order: the scheduled
    start of chunk k+1 is the end of chunk k."""
    s, h = sched(budget=48)
    s.add_request(srpt._req("a", 200, h, 1, srpt.T0 - 1))
    s.add_request(srpt._req("b", 120, h, 2, srpt.T0))
    seen = {"a": 0, "b": 0}
    for _ in range(8):
        out = s.schedule()
        for req_id, n in out.num_scheduled_tokens.items():
            assert s.requests[req_id].num_computed_tokens == seen[req_id] + n
            seen[req_id] += n
    assert seen == {"a": 200, "b": 120}


def test_last_chunk_only_samples(sched):
    """Only the step carrying a prompt's last token can sample it: until
    then the request is a prefill chunk."""
    s, h = sched()
    s.add_request(srpt._req("a", 160, h, 1, srpt.T0))
    flags = []
    for _ in range(3):
        s.schedule()
        flags.append(s.requests["a"].is_prefill_chunk)
    assert flags == [True, True, False]


def test_abort_with_chunks_in_flight_frees_blocks(sched):
    s, h = sched()
    s.add_request(srpt._req("a", 640, h, 1, srpt.T0))
    free0 = s.kv_cache_manager.block_pool.get_num_free_blocks()
    _schedule(s, 3)
    assert s.kv_cache_manager.block_pool.get_num_free_blocks() < free0
    from vllm.v1.request import RequestStatus

    s.finish_requests("a", RequestStatus.FINISHED_ABORTED)
    assert "a" not in s.requests
    assert not s.running
    assert s.schedule().num_scheduled_tokens == {}


def test_long_cap_holds_second_long_prompt(sched):
    """With one long prompt allowed, a second long prompt waits until the
    first has scheduled its last chunk; short prompts are never held."""
    s, h = sched(cap=1, tokens=100)
    s.add_request(srpt._req("l1", 192, h, 1, srpt.T0 - 3))
    s.add_request(srpt._req("l2", 192, h, 2, srpt.T0 - 2))
    s.add_request(srpt._req("s1", 48, h, 3, srpt.T0 - 1))
    steps = _schedule(s, 8)
    first_l2 = next(i for i, st in enumerate(steps) if "l2" in st)
    l1_done = max(i for i, st in enumerate(steps) if "l1" in st)
    assert first_l2 >= l1_done
    assert any("s1" in st for st in steps[: first_l2 + 1])
    assert s.requests["l1"].num_computed_tokens == 192
    assert s.requests["l2"].num_computed_tokens == 192


def test_long_cap_off_interleaves(sched):
    """Without the cap two long prompts are admitted together (the budget
    goes to both in one step at some point)."""
    s, h = sched(cap=0, srpt_on=False, budget=128)
    s.add_request(srpt._req("l1", 160, h, 1, srpt.T0 - 2))
    s.add_request(srpt._req("l2", 160, h, 2, srpt.T0 - 1))
    steps = _schedule(s, 3)
    assert any({"l1", "l2"} <= set(st) for st in steps)


def _starts(s, out):
    return [
        req_id
        for req_id, n in out.num_scheduled_tokens.items()
        if s.requests[req_id].num_computed_tokens == n
    ]


@pytest.mark.parametrize("srpt_on", (True, False))
def test_long_cap_one_long_at_a_time_full_steps(sched, srpt_on):
    """Threshold below the step: without the cap three long prompts share
    every step; with one long prompt allowed, the others wait, the running
    one's chunk grows to fill the step (short prompts keep their share),
    and the next long prompt starts in the step of the previous one's last
    chunk."""

    def run(cap):
        s, h = sched(cap=cap, tokens=100, srpt_on=srpt_on, budget=128, threshold=32)
        for i in range(3):
            s.add_request(srpt._req(f"l{i}", 320, h, i + 1, srpt.T0 - 5 + i))
        s.add_request(srpt._req("s1", 40, h, 9, srpt.T0))
        steps = []
        for _ in range(9):
            out = s.schedule()
            steps.append((dict(out.num_scheduled_tokens), _starts(s, out)))
        return s, steps

    s0, off = run(0)
    assert set(off[0][0]) == {"s1", "l0", "l1", "l2"}
    s1, on = run(1)
    longs_started = [[r for r in started if r.startswith("l")] for _, started in on]
    assert all(len(started) <= 1 for started in longs_started)
    assert [r for st in longs_started for r in st] == ["l0", "l1", "l2"]
    for tokens, _ in on:
        assert sum(1 for r in tokens if r.startswith("l")) <= 2
    # every step but the drain is full
    totals = [sum(tokens.values()) for tokens, _ in on]
    assert totals[:7] == [128] * 7
    assert all(s1.requests[f"l{i}"].num_computed_tokens == 320 for i in range(3))
    assert s1.requests["s1"].num_computed_tokens == 40


def test_long_cap_keeps_threshold_without_cap(sched):
    s, h = sched(cap=0, budget=128, threshold=32)
    s.add_request(srpt._req("l0", 320, h, 1, srpt.T0 - 1))
    s.add_request(srpt._req("l1", 320, h, 2, srpt.T0))
    assert s.schedule().num_scheduled_tokens == {"l0": 32, "l1": 32}


def test_long_cap_releases_on_abort(sched):
    from vllm.v1.request import RequestStatus

    s, h = sched(cap=1, tokens=100)
    s.add_request(srpt._req("l1", 640, h, 1, srpt.T0 - 2))
    s.add_request(srpt._req("l2", 640, h, 2, srpt.T0 - 1))
    _schedule(s, 2)
    assert s.requests["l2"].num_computed_tokens == 0
    s.finish_requests("l1", RequestStatus.FINISHED_ABORTED)
    out = s.schedule()
    assert out.num_scheduled_tokens == {"l2": 64}


def test_long_cap_never_holds_preempted_with_progress(sched):
    s, h = sched(cap=1, tokens=100)
    s.add_request(srpt._req("l1", 640, h, 1, srpt.T0 - 2))
    _schedule(s, 1)
    req = s.requests["l1"]
    assert not s._long_prompt_held(req)  # already counted, computed > 0


# -s18kx(-nra) with the e4m3 prefill indexer scores (indexer_fp8_scores 1 / 2).
_S18KXF = (
    "-s18kxf1",
    "-s18kxf2",
    "-s18kxf1-nra",
    "-s18kxf2-nra",
    "-s18kx-rw4",
    "-s18kx-psd",
    "-s18kx-psd-cs",
    "-s18kx-psd-cs16",
    "-s18kx-psd-cs-dw",
    "-s18kx-psd-cs16-dw",
    "-s18kx-psd-cs-rw4",
    "-s18kx-psd-cs-rw4-ac",
    "-s18kx-psd-cs16-ac",
    "-s18kx-psd-cs16-dw-ac",
    "-s18kx-psd-cs16-dw-ac-sf",
    "-s18kx-psd-cs16-dw-ac-sf-mlr2",
    "-s18kx-psd-cs16-dw-ac-sf-pt32",
    "-s18kx-psd-cs16-dw-ac-sf-mlr2-pt32",
    "-s18kx-psd-cs16-dw-ac-sf-pt32-b640",
    "-s18kx-psd-cs16-dw-ac-sf-mlr2-pt32-b640",
)


def test_s18k_is_s18x6_with_the_pp_msa_kernel_levers():
    """-s18k = -s18x6 (-s18 with 6 extra ring steps) plus the TP 1 stage's bitwise MSA / indexer levers
    and the wide-page staging DMA; no other profile turns the TP 1 layout knobs on (PP only)."""
    from vllm_torchtpu.models.minimax_m3.experimental import profiles

    s18k = profiles.PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18k"]
    s18x6 = profiles.PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18x6"]
    changed = {slot for slot in s18k if s18k[slot] != s18x6.get(slot)}
    assert changed == set(profiles.PP8_MSA_KERNELS) | {"raiden_wide_page_dma"}
    assert s18k["raiden_wide_page_dma"] == ("on",)
    for name, profile in profiles.PROFILES.items():
        for slot in ("msa_local_heads_glue", "msa_local_heads_pairs_merge"):
            if profile.get(slot, ("off",)) != ("off",):
                assert name.endswith(("-s18k", "-s18kp", "-s18kpo8", "-s18kx", "-s18kx-nra", *_S18KXF)), (name, slot)


def test_s18kpo8_is_s18kp_with_w8a8_linears():
    """-s18kpo8 = -s18kp (-s18k with pairs on every layer) plus W8A8 (per-token e4m3) for the
    stage's bf16-input e4m3 linears at every bucket up to the 16384-row step."""
    from vllm_torchtpu.models.minimax_m3.experimental import profiles

    o8 = profiles.PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kpo8"]
    s18kp = profiles.PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kp"]
    changed = {slot: o8[slot] for slot in o8 if o8[slot] != s18kp.get(slot)}
    assert changed == {"fp8_w8a8_min_rows": ("1",), "fp8_w8a8_max_rows": ("16384",)}


def test_s18kx_is_s18kpo8_with_the_tp1_attention_levers():
    """-s18kx = -s18kpo8 plus the bitwise TP 1 attention levers (q prerotate, fused pairs epilogue,
    "p" mask); those knobs are off in every other profile."""
    from vllm_torchtpu.models.minimax_m3.experimental import profiles

    kx = profiles.PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx"]
    o8 = profiles.PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kpo8"]
    levers = {
        "pp_prefill_q_prerotate": ("on",),
        "msa_pairs_fused_epilogue": ("on",),
        "msa_pairs_mask": ("p",),
    }
    assert {slot: kx[slot] for slot in kx if kx[slot] != o8.get(slot)} == levers
    for name, profile in profiles.PROFILES.items():
        if name.endswith(("-s18kx", "-s18kx-nra", *_S18KXF)):
            continue
        for slot in levers:
            assert profile.get(slot, ("off",)) == ("off",), (name, slot)


def test_s18kxf_is_s18kx_with_fp8_indexer_scores():
    """-s18kxf<m>(-nra) = -s18kx(-nra) plus indexer_fp8_scores=<m>, nothing else."""
    from vllm_torchtpu.models.minimax_m3.experimental import profiles

    p = "agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-"
    for base in ("s18kx", "s18kx-nra"):
        for mode in ("1", "2"):
            name = p + base.replace("s18kx", f"s18kxf{mode}")
            got, want = profiles.PROFILES[name], profiles.PROFILES[p + base]
            assert {s: got[s] for s in got if got[s] != want.get(s)} == {
                "indexer_fp8_scores": (mode,)
            }, name
            assert int(want["indexer_prescaled_keys"][0]) >= 1, name


def test_s18kx_rw4_is_s18kx_with_four_register_workers():
    """-s18kx-rw4 = -s18kx plus pp_stage3_register_workers=4 (async kept on)."""
    from vllm_torchtpu.models.minimax_m3.experimental import profiles

    p = "agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-"
    got, want = profiles.PROFILES[p + "s18kx-rw4"], profiles.PROFILES[p + "s18kx"]
    assert {s: got[s] for s in got if got[s] != want.get(s)} == {
        "pp_stage3_register_workers": ("4",)
    }
    assert want["pp_stage3_register_async"] == ("on",)


def test_s18kx_psd_cs16_ac_is_psd_cs16_with_async_cleanup():
    """-s18kx-psd-cs16-ac = -s18kx-psd-cs16 plus pp_stage3_async_cleanup."""
    from vllm_torchtpu.models.minimax_m3.experimental import profiles

    p = "agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-"
    got = profiles.PROFILES[p + "s18kx-psd-cs16-ac"]
    want = profiles.PROFILES[p + "s18kx-psd-cs16"]
    assert {s: got[s] for s in got if got[s] != want.get(s)} == {
        "pp_stage3_async_cleanup": ("on",)
    }


def test_s18kx_psd_cs16_dw_ac_stacks_the_window_and_async_cleanup():
    """-s18kx-psd-cs16-dw-ac = -s18kx-psd-cs16 plus pp_draft_kv_window 128 and
    pp_stage3_async_cleanup."""
    from vllm_torchtpu.models.minimax_m3.experimental import profiles

    p = "agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-"
    got = profiles.PROFILES[p + "s18kx-psd-cs16-dw-ac"]
    want = profiles.PROFILES[p + "s18kx-psd-cs16"]
    assert {s: got[s] for s in got if got[s] != want.get(s)} == {
        "pp_draft_kv_window": ("128",),
        "pp_stage3_async_cleanup": ("on",),
    }


def test_s18kx_psd_is_s18kx_with_the_deferred_pack_sync():
    """-s18kx-psd = -s18kx plus pp_stage3_pack_sync_deferred (async kept on)."""
    from vllm_torchtpu.models.minimax_m3.experimental import profiles

    p = "agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-"
    got, want = profiles.PROFILES[p + "s18kx-psd"], profiles.PROFILES[p + "s18kx"]
    assert {s: got[s] for s in got if got[s] != want.get(s)} == {
        "pp_stage3_pack_sync_deferred": ("on",)
    }
    assert want["pp_stage3_register_async"] == ("on",)


def test_s18kx_psd_cs_is_s18kx_psd_with_chunk_staging():
    """-s18kx-psd-cs = -s18kx-psd plus pp_stage3_chunk_staging 8 (async and
    pull chunks kept on)."""
    from vllm_torchtpu.models.minimax_m3.experimental import profiles

    p = "agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-"
    got = profiles.PROFILES[p + "s18kx-psd-cs"]
    want = profiles.PROFILES[p + "s18kx-psd"]
    assert {s: got[s] for s in got if got[s] != want.get(s)} == {
        "pp_stage3_chunk_staging": ("8",)
    }
    assert want["pp_stage3_register_async"] == ("on",)
    assert want["pp_stage3_pull_chunk_tokens"] != ("0",)


def test_s18kx_psd_cs16_is_s18kx_psd_cs_with_window_16():
    """-s18kx-psd-cs16 = -s18kx-psd-cs with pp_stage3_chunk_staging 16."""
    from vllm_torchtpu.models.minimax_m3.experimental import profiles

    p = "agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-"
    got = profiles.PROFILES[p + "s18kx-psd-cs16"]
    want = profiles.PROFILES[p + "s18kx-psd-cs"]
    assert {s: got[s] for s in got if got[s] != want.get(s)} == {
        "pp_stage3_chunk_staging": ("16",)
    }


def test_s18kx_psd_cs_rw4_is_psd_cs_with_four_register_workers():
    """-s18kx-psd-cs-rw4 = -s18kx-psd-cs plus pp_stage3_register_workers 4."""
    from vllm_torchtpu.models.minimax_m3.experimental import profiles

    p = "agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-"
    got = profiles.PROFILES[p + "s18kx-psd-cs-rw4"]
    want = profiles.PROFILES[p + "s18kx-psd-cs"]
    assert {s: got[s] for s in got if got[s] != want.get(s)} == {
        "pp_stage3_register_workers": ("4",)
    }


def test_s18kx_psd_cs_rw4_ac_is_psd_cs_rw4_with_async_cleanup():
    """-s18kx-psd-cs-rw4-ac = -s18kx-psd-cs-rw4 plus pp_stage3_async_cleanup
    (async kept on)."""
    from vllm_torchtpu.models.minimax_m3.experimental import profiles

    p = "agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-"
    got = profiles.PROFILES[p + "s18kx-psd-cs-rw4-ac"]
    want = profiles.PROFILES[p + "s18kx-psd-cs-rw4"]
    assert {s: got[s] for s in got if got[s] != want.get(s)} == {
        "pp_stage3_async_cleanup": ("on",)
    }
    assert want["pp_stage3_register_async"] == ("on",)


def test_long_cap_held_prompt_reserves_no_budget(sched):
    """A shorter long prompt the cap holds must not reserve budget out of
    the running long prompt's chunks: before the fix the running chunk was
    cut to 0 for it and 8 of every 9 steps were empty (until the starved
    limit forced a chunk)."""
    s, h = sched(cap=1, tokens=100, srpt_on=True, budget=128, threshold=128)
    s.add_request(srpt._req("l0", 1280, h, 1, srpt.T0 - 5))
    assert _schedule(s, 1) == [{"l0": 128}]
    s.add_request(srpt._req("l1", 320, h, 2, srpt.T0 - 4))
    steps = _schedule(s, 9)
    assert steps == [{"l0": 128}] * 9
    assert _schedule(s, 1) == [{"l1": 128}]


def test_r21_profiles_add_only_sched_finish_and_the_long_cap():
    from vllm_torchtpu.models.minimax_m3.experimental import profiles

    base = "agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs16-dw-ac"
    ac = profiles.PROFILES[base]
    sf = profiles.PROFILES[base + "-sf"]
    mlr2 = profiles.PROFILES[base + "-sf-mlr2"]
    assert {k for k in sf if sf[k] != ac.get(k)} == {"staging_sched_finish"}
    assert sf["staging_sched_finish"] == ("on",)
    assert {k for k in mlr2 if mlr2[k] != sf.get(k)} == {"pp_max_long_running"}
    assert mlr2["pp_max_long_running"] == ("2",)
