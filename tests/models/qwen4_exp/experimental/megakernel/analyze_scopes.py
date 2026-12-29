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
"""Per-scope device time of the whole-step call from a jax.profiler xplane (VLLM_TPU_MK_SCOPES).

usage: analyze_scopes.py <profile dir> <calls profiled>
Sums event durations by name on /device:TPU:0, per line, divided by the call count.
"""

import collections
import glob
import sys

from jax.profiler import ProfileData

f = sorted(glob.glob(sys.argv[1] + "/**/*.xplane.pb", recursive=True))[-1]
n = int(sys.argv[2])
pd = ProfileData.from_file(f)
for plane in pd.planes:
    if plane.name != "/device:TPU:0":
        continue
    for line in plane.lines:
        tot, cnt = collections.Counter(), collections.Counter()
        for ev in line.events:
            tot[ev.name] += ev.duration_ns
            cnt[ev.name] += 1
        if not tot:
            continue
        print(f"LINE {line.name} events {sum(cnt.values())}")
        for name, d in sorted(tot.items(), key=lambda x: -x[1])[:45]:
            print(
                f"SCOPE {line.name[:24]:24s} {d / n / 1e3:9.1f} us x{cnt[name] / n:6.1f} {name[:80]}"
            )
