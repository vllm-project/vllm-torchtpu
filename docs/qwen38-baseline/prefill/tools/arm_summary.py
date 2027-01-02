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
"""ARM_SUMMARY lines from one host's server log (read on stdin, tpu_pjrt_client lines
already removed).

Prints "ARM_SUMMARY arm=K <item> <value>" lines: the effective libtpu flags of one
server process and their check against EXPECT_FLAGS (the arm's preset plus
env_override's appended defaults; the last argv token of a flag name is the effective
one, and a name given twice with different values is listed after DUP), the MoE path
lines (fused EP armed / not engaged, W4A8 or FP8 per-channel requant (b78 and main
wording), shared-expert fold, route-plan kernel, built programs, adaptive armed), online
FP8, NVFP4 dummy init, PP hand-off depth, chunk-scheduler cost table and admission
patch, PCP attention KV block (requested, and the block the history kernel traced), the
mp multihost node rank line, the chips libtpu placed this host's processes on ("current
host id"), memory and KV pool lines, unread environment variables, error counts.
--flags-only prints just the flag lines (a check during the run).

usage: arm_summary.py K MOE EXPECT_FLAGS [--flags-only] < server.log
"""

import re
import sys

ARGV = re.compile(r"[IWEF]\d{4} [\d:.]+\s+(\d+) \S+\] argv\[(\d+)\]: '(.*)'\s*$")
CUT = 600


def clip(line):
    line = line.rstrip("\n")
    i = line.find("] ")
    msg = line[i + 2 :] if 0 <= i < 160 else line
    return msg[:CUT]


class Item:
    def __init__(self, pattern, keep=1, distinct=False):
        self.pattern, self.keep, self.distinct = pattern, keep, distinct
        self.count, self.samples = 0, []

    def feed(self, line):
        if self.pattern not in line:
            return
        self.count += 1
        s = clip(line)
        if len(self.samples) < self.keep and (
            not self.distinct or s not in self.samples
        ):
            self.samples.append(s)


def main():
    k, moe, expect_path = sys.argv[1:4]
    flags_only = "--flags-only" in sys.argv[4:]
    items = {
        "fused_armed": Item("Fused EP MoE armed |"),
        "fused_not_engaged": Item("Fused EP MoE not engaged", keep=3, distinct=True),
        "fused_chunk_inert": Item(
            "Fused EP MoE armed, so TPU_MOE_COLLECTION_CHUNK_SIZE"
        ),
        "nvfp4_w4a8": Item("NVFP4 fused EP W4A8 enabled"),
        "nvfp4_gmm_w4a16": Item("NVFP4 GMM W4A16 enabled"),
        "nvfp4_prepared": Item("NVFP4 MoE weights prepared"),
        "fp8_moe_requant": Item("FP8 weights transposed for GMM kernel"),
        "moe_requant_gmm": Item("weights requantized to", keep=2, distinct=True),
        "fp8_requantizing": Item("[MoE requantization]: re-quantizing MoE weights"),
        "shared_fold": Item("shared expert folded into the op on"),
        "route_plan": Item("route-plan kernel:", keep=4, distinct=True),
        "slab_tables": Item("fused_ep_moe_v2: ", keep=2, distinct=True),
        "built_program": Item("fused EP MoE: built program", keep=2),
        "adaptive_armed": Item("Experimental adaptive fused MoE armed"),
        "online_fp8": Item("TPU online FP8 validated", keep=2, distinct=True),
        "nvfp4_dummy": Item("Initialized NVFP4 dummy"),
        "pp_buffered": Item("PP buffered: ", keep=3, distinct=True),
        "pp_scheduler": Item("Pipeline chunk scheduler", keep=3, distinct=True),
        "pp_admission": Item("pipeline engine admits new requests"),
        "pp_admission_missing": Item("Pipeline admission not installed"),
        "pcp_attn": Item("PCP streaming attention:", keep=2, distinct=True),
        "pcp_attn_block": Item(
            "PCP streaming attention history block:", keep=3, distinct=True
        ),
        "topology_mesh": Item("Topology aware mesh not applied"),
        "mp_node_rank": Item("TPU mp multihost: node_rank=", keep=1),
        "placement": Item("current host id:", keep=8, distinct=True),
        "gdn_ckpt": Item("prefill checkpoints", keep=2, distinct=True),
        "memory": Item("Memory statistics", keep=8, distinct=True),
        "kv_override": Item("Overriding num_gpu_blocks", keep=8, distinct=True),
        "kv_size": Item("KV cache size:", keep=2, distinct=True),
        "profile_skip": Item("Skipping the profile run"),
        "unread_env": Item("Environment variables that nothing reads"),
        "appended_flag": Item(
            "Appended default flag to LIBTPU_INIT_ARGS", keep=2, distinct=True
        ),
        "traceback": Item("Traceback (most recent call last)"),
        "resource_exhausted": Item("RESOURCE_EXHAUSTED", keep=2),
    }
    argv, first_tid, procs = {}, None, set()
    for line in sys.stdin:
        m = ARGV.search(line)
        if m:
            tid, idx, tok = m.group(1), int(m.group(2)), m.group(3)
            if idx == 0:
                procs.add(tid)
            if first_tid is None and idx == 0:
                first_tid = tid
            if tid == first_tid:
                argv[idx] = tok
            continue
        if not flags_only:
            for item in items.values():
                item.feed(line)
    out = []
    toks = [argv[i] for i in sorted(argv)]
    xla = [t for t in toks if t.startswith("--xla")]
    bounds = [t for t in toks if t.startswith("--deepsea_host_bounds=")]
    out.append(
        f"libtpu_argv processes={len(procs)} {' '.join(bounds)} "
        f"{' '.join(xla) or 'none-seen'}"
    )
    with open(expect_path) as fh:
        expect = [t.strip() for t in fh if t.strip()]
    if not toks:
        out.append("flags_check UNKNOWN (no libtpu argv lines yet)")
    else:
        have = {}
        for t in toks:
            have.setdefault(t.split("=", 1)[0], []).append(t)
        # libtpu parses argv in order, so the last token of a flag name is its effective
        # value.
        missing = [t for t in expect if have.get(t.split("=", 1)[0], [""])[-1] != t]
        line = (
            "flags_check ok"
            if not missing
            else "flags_check MISMATCH "
            + " ".join(
                f"{t}(argv:{','.join(have.get(t.split('=', 1)[0], [])) or 'absent'})"
                for t in missing
            )
        )
        dups = [",".join(v) for v in have.values() if len(set(v)) > 1]
        out.append(line + (" DUP " + " ".join(dups) if dups else ""))
    if not flags_only:
        for name, item in items.items():
            if (
                name in ("fused_not_engaged", "traceback", "resource_exhausted")
                or item.count
            ):
                out.append(
                    f"{name} count={item.count}"
                    + "".join(f" | {s}" for s in item.samples)
                )
        # A PROFILE=prefill arm (moe "profile") arms fused EP v2 through the model plan
        # profile.
        if moe in ("v2", "profile") and not items["fused_armed"].count:
            out.append(f"WARN MOE={moe} but no 'Fused EP MoE armed' line in this log")
        if moe in ("v2", "profile") and items["fused_not_engaged"].count:
            out.append(
                f"WARN MOE={moe} but fused EP was not engaged "
                f"{items['fused_not_engaged'].count} time(s)"
            )
    for line in out:
        print(f"ARM_SUMMARY arm={k} {line}", flush=True)


if __name__ == "__main__":
    main()
