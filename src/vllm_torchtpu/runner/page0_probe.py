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
"""Page 0 of the decode megakernel's pools (form A's zero page) over a run's
life, to locate what writes it.

Off unless TPU_MK_PAGE0_PROBE is set to a served-step period. Each rank logs
PAGE0_PROBE {...} (the pools whose page 0 holds non-zero elements, as
MkEngine.page0_nonzero counts them) after the KV cache is laid, after each
dummy run (with its rows and whether the megakernel was forced) and each
precompile pass, just before and at the first served step, every `period`
served steps, and at exit; a probe whose reading equals the last one is not
logged, except the first step and exit.
"""

import atexit
import contextlib
import json
import logging

from vllm_torchtpu import mk_envs as envs

logger = logging.getLogger(__name__)


def _read(runner):
    """Page 0's non-zero element count of each backbone layer's pools on this
    rank, by "<layer>.<pool>" (those with any), as MkEngine.page0_nonzero
    counts them; None before the pools are laid."""
    import torch

    eng = getattr(runner, "_mk_engine", None)
    if eng is None or not getattr(eng, "layer_pools", None):
        return None
    keys, counts = [], []
    for lp in eng.layer_pools:
        for name, t in sorted(lp.pools.items()):
            p0 = t[0]
            if p0.is_floating_point():
                p0 = p0.float()
            keys.append(f"{lp.layer}.{name}")
            counts.append((p0 != 0).sum().to(torch.int64).reshape(1))
    if not counts:
        return {}
    got = torch.cat(counts).cpu().tolist()
    return {k: int(n) for k, n in zip(keys, got) if n}


def install(runner) -> None:
    period = envs.TPU_MK_PAGE0_PROBE
    if period <= 0:
        return
    st: dict = {"last": "unset", "dummies": 0, "steps": 0}

    def log(tag, extra=None, force=False):
        try:
            d = _read(runner)
        except Exception as e:  # noqa: BLE001
            logger.warning("PAGE0_PROBE %s not read: %r", tag, e)
            return
        key = None if d is None else json.dumps(d, sort_keys=True)
        if not force and key == st["last"]:
            return
        st["last"] = key
        eng = getattr(runner, "_mk_engine", None)
        rec = {
            "tag": tag,
            "rank": getattr(eng, "rank", None),
            "pools": None if d is None else len(d),
            "words": None if d is None else sum(d.values()),
            "first": None if d is None else dict(list(d.items())[:4]),
        }
        rec.update(extra or {})
        logger.warning("PAGE0_PROBE %s", json.dumps(rec, default=str))

    orig_kv = runner.initialize_kv_cache

    def initialize_kv_cache(*a, **k):
        out = orig_kv(*a, **k)
        log("kv_laid", force=True)
        return out

    runner.initialize_kv_cache = initialize_kv_cache

    orig_dummy = runner._dummy_run

    def _dummy_run(*a, **k):
        try:
            return orig_dummy(*a, **k)
        finally:
            st["dummies"] += 1
            eng = getattr(runner, "_mk_engine", None)
            log(
                f"dummy#{st['dummies']}",
                {
                    "rows": a[0] if a else k.get("num_tokens"),
                    "mk_forced": getattr(eng, "_force", None),
                },
            )

    runner._dummy_run = _dummy_run

    orig_pt = runner._precompile_timed

    @contextlib.contextmanager
    def _precompile_timed(name):
        with orig_pt(name):
            yield
        log(f"precompile:{name}")

    runner._precompile_timed = _precompile_timed

    orig_ex = runner.execute_model

    def execute_model(*a, **k):
        if st["steps"] == 0:
            # Every warm-up and post-warm-up pass (the connector's after_warm_up
            # included) is behind this point and no served step has run.
            log("pre_first_step", force=True)
        out = orig_ex(*a, **k)
        st["steps"] += 1
        n = st["steps"]
        if n == 1:
            log("first_step", force=True)
        elif n % period == 0:
            log(f"step#{n}")
        return out

    runner.execute_model = execute_model
    atexit.register(lambda: log("exit", {"steps": st["steps"]}, force=True))
    logger.warning("PAGE0_PROBE installed (period %d served steps)", period)
