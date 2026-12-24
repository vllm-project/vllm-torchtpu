# SPDX-License-Identifier: Apache-2.0
"""mb MB_PROF_DEVTL: per device, the named scopes' durations in order within the last XLA module."""

from types import SimpleNamespace as NS

from vllm_torchtpu.kernels.experimental.mkb.tools import mb


def _ev(name, start, dur):
    return NS(name=name, start_ns=start, duration_ns=dur)


def test_dev_timeline_last_module_in_order():
    mods = NS(name="XLA Modules", events=[_ev("m", 0, 1000), _ev("m", 2000, 1000)])
    ops = NS(name="XLA Ops", events=[_ev("mk_s27_ar2", 2100, 50000)])
    sc = NS(name="Scopes", events=[_ev("mk_s27_ar2", 100, 9000), _ev("mk_s27_ar2", 2600, 3000),
                                   _ev("mk_s27_ar2", 2200, 1000), _ev("mk_s26_routed", 2300, 2000),
                                   _ev("other", 2400, 5)])
    planes = [NS(name="/device:TPU:3", lines=[mods, ops, sc]), NS(name="/device:TPU:0 SparseCore 0", lines=[sc]),
              NS(name="/host:CPU", lines=[sc])]
    got = mb.dev_timeline(planes, ["mk_s27_ar2", "mk_s26_routed"])
    assert got == {3: {"mk_s27_ar2": [1.0, 3.0], "mk_s26_routed": [2.0]}}
    assert mb.dev_timeline(planes, []) == {}
