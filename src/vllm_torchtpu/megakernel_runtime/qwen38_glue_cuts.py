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
"""VLLM_TPU_GLUE_CUTS: small exact XLA cuts around the whole-step call, PLE and inputs.

Each cut computes the same values as the code it replaces; it only trims XLA ops.

- `ringsel`: the whole-step QSA writers update the indexer ring with selects (ring row r
  is request r's), not a gather/scatter.
- `ringreuse`: the whole-step QSA writers reuse the ring rows the kernel inputs already
  read instead of reading them again.
- `pairfull`: no read of the old main-KV rows for a stacked group whose layers write
  every head slot of the rows.
- `mainrows`: main K/V rows go to the pool by row DMAs, not by an XLA scatter.
- `gdnrb`: the GDN blocks pick the read-offset column with selects, not a gather.
- `pleconvsel`: per-request PLE conv metadata by compare-selects at decode sizes.
- `plelookupsel`: per-request PLE lookup metadata by compare-selects at decode sizes.
- `wrdma`: `write_region` overlaps its row DMAs inside a grid step.
- `inputs32`: fused_step_inputs bookkeeping in int32.
- `ngrampack`: the speculative n-gram records packed into one tensor.
- `hcfold4`: a 4-row bucket's HC all-reduce sends only its valid rows (8 rows of h/2
  lanes).
"""

from __future__ import annotations

from vllm_torchtpu import envs

CUTS = (
    "ringsel",
    "ringreuse",
    "pairfull",
    "mainrows",
    "gdnrb",
    "pleconvsel",
    "plelookupsel",
    "wrdma",
    "inputs32",
    "ngrampack",
    "hcfold4",
)


def glue_cuts(raw: str | None = None) -> frozenset[str]:
    """The cuts named by VLLM_TPU_GLUE_CUTS (`raw` overrides the env, for tests)."""
    raw = (envs.VLLM_TPU_GLUE_CUTS if raw is None else raw) or ""
    parts = {p.strip().lower() for p in raw.split(",") if p.strip()}
    if parts & {"1", "all", "true"}:
        return frozenset(CUTS)
    parts -= {"0", "false", "off"}
    unknown = parts - set(CUTS)
    assert not unknown, f"VLLM_TPU_GLUE_CUTS: unknown cuts {sorted(unknown)}; known {CUTS}"
    return frozenset(parts)


def glue_cut(name: str) -> bool:
    """Whether cut `name` is on."""
    assert name in CUTS, name
    return name in glue_cuts()
