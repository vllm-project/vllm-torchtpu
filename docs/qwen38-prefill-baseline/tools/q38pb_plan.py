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
"""Validates the q38pb-prefill arms and writes each arm's settings (stdlib only; every
host runs it before any boot).

An arm is LAYOUT[@LABEL][@KEY=VALUE...]. Harness keys: MOE=v2|adaptive|gmm (MoE env
preset, default v2), FLAGS=gxd|doc (LIBTPU_INIT_ARGS preset, default gxd), SCOFF=1 (adds
the SparseCore scatter/gather/sort offload-off flags), XFLAGS=--flag=v,... (extra libtpu
flags; one with a preset flag's name replaces it), MODEL=<model dir> (default: the first
of MODELS), LAYERS=<n> (serve the first n layers: num_hidden_layers and layer_types
truncated; a proxy of a deeper pipeline's stages), W=w2,w1 (workloads in order),
CONCS=c,c,..., KV=, MNBT=, MAXSEQS= (default --maxseqs), ATTN=default|base|kv2|auto (PCP
streaming attention history KV block: default = the overlay's own defaults, the switches
unset (the frontier branch's port defaults to auto pages + lean; b78 has no switches);
base = TPU_PCP_ATTN_KV_PAGES=1 + TPU_PCP_ATTN_LEAN=0 (the kernel before the KV block);
kv2 = KV_PAGES=2 + LEAN=1; auto = KV_PAGES=auto + LEAN=1; all but default need
STACK=main), NODE_ORDER=w0,w1,... (node rank r runs on TPU worker w_r, a permutation of
the slice's workers with w_0 = 0; default the worker order: vLLM's global rank = node
rank x 8 + local rank, so a pipeline stage's hosts follow it) or NODE_ORDER=auto (the
script takes host 0's order: placement.py's suggestion over an earlier arm's chip
placement, or the worker order on an arm with no earlier placement, the first arm
included). Once every host has logged its chips (about a minute into the boot), the
script checks the arm's stages of several hosts: if one is not a chip box, an arm
without NODE_ORDER or with NODE_ORDER=auto restarts once in placement.py's suggested
order (ARM_REORDER); an explicit order, or a restarted arm still not boxes, is skipped
at once (ARM_PLACEMENT_FAIL); an auto arm that booted in worker order also restarts once
when placement.py's order gives better boxes. A_NODE_ORDER_SRC (default | explicit |
auto) tells the script which case an arm is, PROFILE=prefill (STACK=main: the overlay's
qwen3.8-2.4t-prefill model plan profile arms fused EP v2 through --additional-config
instead of the MoE env preset, so no MOE= key and every MoE preset variable is unset;
PCP stages at TP1 only, as the profile refuses others at startup),
PROFILE_OFF=feature,... (the profile's features to leave at their defaults, which hands
each setting back to its variable; fused_moe_ep_v2 stays on), ACFG=key:value,... (keys
added to the servers' --additional-config, e.g. ACFG=tpu_pcp_attn_kv_pages:4; a value is
JSON where it parses as JSON (4, true, "4"), else a plain string (auto); refused: a key
the harness writes itself (tpu_online_fp8, model_plan), a key given twice, and with
--src-root a key no overlay source names). Any other KEY=VALUE goes to the servers'
environment after the presets (so it can re-set a variable a preset unsets). --stack
picks the tree's MoE presets: b78 (b78ca1156: the route-plan kernel switch exists) or
main (origin/main plus the frontier branch's ports: the route-plan,
shared-expert fold and pair-step switches are set when the overlay reads them, the fold
on only at TP > 1, where the shared expert's reduce-scatter has ICI to hide behind;
plain main has none of them and never runs the route-plan kernel in serving:
fused_ep_moe_v2 defaults use_route_kernel=False and the adapter does not pass it). With
--src-root (the overlay's src/), every MOE_* / TPU_MOE_* / USE_MOE_* / TPU_PP_* /
TPU_PCP_* / RAGGED_GATHER_* variable an arm sets must be named in the overlay's
vllm_torchtpu sources: a preset variable the overlay lacks fails the plan (an optional
port variable is dropped with a PLAN_WARN), a pass-through one fails it (typo or removed
knob; on STACK=main also the knobs main keeps only to refuse at startup). A PP x PCP arm
fails the plan when the overlay's platforms/pp_validation.py still refuses pipeline
stages of several devices (`_serves_stages_of_several_devices` returns False, as on
origin/main since #4729). Refused: an FP8 checkpoint on a 4-host (16-chip) slice unless
LAYERS <= 46 (all 92 layers' experts are ~69 GiB per core there) and two arms with the
same name (LAYOUT or LAYOUT-LABEL), so every RESULT line, run directory and table names
one arm.

Writes into OUT_DIR: arms.count; arm<K>.sh (shell variables A_*), arm<K>.env (VAR=VALUE
lines for the servers), arm<K>.unset (variables the servers must not see), arm<K>.flags
(the libtpu flags the servers' argv must show: the preset's plus env_override's appended
defaults); cells.w2 / cells.w1 ("C:N ..." over the arms that run the workload). Prints
PLAN / PLAN_WARN lines; PLAN_ERROR and exit 2 on any invalid arm.

usage: q38pb_plan.py --arms ARMS --nhost N --models-root DIR --models "D1 D2"
                     --workloads "w2 w1" --concs "1 2 ..." --nmult 16 --nmin 64
                     --maxseqs 64 --client ids --prof 0 --prof-conc 16 --sc-offload
                     67108864 --out OUT_DIR [--stack b78|main] [--src-root DIR]
"""

import argparse
import json
import os
import re
import shlex
import sys

# name: (PP, PCP, TP, default MNBT, default KV blocks, hosts); 8 TensorCores per host (4
# tpu7x chips).
LAYOUTS = {
    "pp4pcp8": (4, 8, 1, 32768, 2048, 4),
    "pcp16tp2": (1, 16, 2, 65536, 1024, 4),
    "pp8pcp8": (8, 8, 1, 32768, 2048, 8),
    "pp4pcp16": (4, 16, 1, 65536, 2048, 8),
    "pp2pcp16": (2, 16, 1, 65536, 2048, 4),
    "pcp16tp4": (1, 16, 4, 65536, 2048, 8),
    "pcp32tp2": (1, 32, 2, 65536, 1536, 8),
    "pp2pcp32": (2, 32, 1, 65536, 2048, 8),
}
for _name, (_pp, _pcp, _tp, _m, _kv, _h) in LAYOUTS.items():
    assert _pp * _pcp * _tp == 8 * _h, _name

MOE_VARS = (
    "MOE_FUSED_EP_KERNEL_IMPL",
    "USE_MOE_FUSED_EP_KERNEL",
    "MOE_FUSED_EP_ENABLE_W4A8",
    "MOE_REQUANTIZE_BLOCK_SIZE",
    "MOE_FUSED_EP_V2_SHARDED_PLAN",
    "MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE",
    "MOE_FUSED_EP_V2_ROUTE_KERNEL",
    "TPU_MOE_SKIP_PADDED_TOKENS",
    "TPU_MOE_COLLECTION_CHUNK_SIZE",
    "RAGGED_GATHER_REDUCE_VERSION",
)
# b78ca1156's measured set (its commit message), except TPU_MOE_SKIP_PADDED_TOKENS=0: =1
# adds a blocking host-to-device copy per forward on torch_tpu 0.3.0 and masks nothing
# in PCP steps. The block size is the NVFP4 W4A8 block only: for FP8 experts any value
# makes fused v2 refuse them (per-channel scales only) and the layer silently runs GMM.
MOE_V2 = {
    "MOE_FUSED_EP_KERNEL_IMPL": "v2",
    "USE_MOE_FUSED_EP_KERNEL": "1",
    "MOE_FUSED_EP_ENABLE_W4A8": "1",
    "MOE_FUSED_EP_V2_SHARDED_PLAN": "1",
    "MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE": "2",
    "MOE_FUSED_EP_V2_ROUTE_KERNEL": "1",
    "TPU_MOE_SKIP_PADDED_TOKENS": "0",
}
# The summary doc's / Dec 17-18 environment (experimental adaptive kernel).
MOE_ADAPTIVE = {
    "MOE_FUSED_EP_KERNEL_IMPL": "adaptive",
    "USE_MOE_FUSED_EP_KERNEL": "1",
    "MOE_FUSED_EP_ENABLE_W4A8": "1",
    "MOE_REQUANTIZE_BLOCK_SIZE": "256",
    "MOE_FUSED_EP_V2_SHARDED_PLAN": "0",
    "TPU_MOE_SKIP_PADDED_TOKENS": "0",
    "TPU_MOE_COLLECTION_CHUNK_SIZE": "65536",
    "RAGGED_GATHER_REDUCE_VERSION": "v3",
}
# FP8 fallback: gmm_v2 with vLLM's all-gather / reduce-scatter, chunked.
MOE_GMM = {
    "TPU_MOE_COLLECTION_CHUNK_SIZE": "4096",
    "RAGGED_GATHER_REDUCE_VERSION": "v3",
}
# STACK=main: origin/main has no MOE_FUSED_EP_V2_ROUTE_KERNEL and never runs #3726's
# route-plan kernel in serving (fused_ep_moe_v2 defaults use_route_kernel=False; the
# adapter does not pass it). The frontier branch's port of the fused EP v2 commits
# (shared-expert fold, combine kernel, pair steps) brings back ROUTE_KERNEL and adds
# FOLD_SHARED_EXPERT / PAIR_STEPS, all default on as in b78ca1156; the preset sets the
# three when the overlay reads them, else leaves them out. The fold is on only at TP >
# 1: at TP1 (every PP x PCP layout) the shared expert's reduce-scatter is the identity,
# so the fold only adds its two optimization barriers and a second op (b78 ran it on
# there; an arm can still set MOE_FUSED_EP_V2_FOLD_SHARED_EXPERT=1 for that A/B).
MOE_VARS_MAIN = tuple(v for v in MOE_VARS if v != "MOE_FUSED_EP_V2_ROUTE_KERNEL") + (
    "MOE_FUSED_EP_V2_FOLD_SHARED_EXPERT",
    "MOE_FUSED_EP_V2_PAIR_STEPS",
    "MOE_FUSED_EP_V2_ROUTE_KERNEL",
)
MOE_V2_MAIN = {k: v for k, v in MOE_V2.items() if k != "MOE_FUSED_EP_V2_ROUTE_KERNEL"}
MOE_V2_MAIN_PORTS = {
    "MOE_FUSED_EP_V2_ROUTE_KERNEL": "1",
    "MOE_FUSED_EP_V2_FOLD_SHARED_EXPERT": "1",
    "MOE_FUSED_EP_V2_PAIR_STEPS": "1",
}
FOLD_VAR = "MOE_FUSED_EP_V2_FOLD_SHARED_EXPERT"
# PCP streaming attention history KV block (the 2-page change on the frontier
# branch): auto takes 2 pages when they fit. The port of the change to main defaults
# to auto + lean, so base spells out 1 page and lean off.
ATTN_VARS = (
    "TPU_PCP_ATTN_KV_PAGES",
    "TPU_PCP_ATTN_Q_ROWS",
    "TPU_PCP_ATTN_Q_UNROLL",
    "TPU_PCP_ATTN_LEAN",
)
ATTN_PRESETS = {
    "default": {},
    "base": {"TPU_PCP_ATTN_KV_PAGES": "1", "TPU_PCP_ATTN_LEAN": "0"},
    "kv2": {"TPU_PCP_ATTN_KV_PAGES": "2", "TPU_PCP_ATTN_LEAN": "1"},
    "auto": {"TPU_PCP_ATTN_KV_PAGES": "auto", "TPU_PCP_ATTN_LEAN": "1"},
}
# Variables with these prefixes must be named in the overlay's sources (--src-root).
GATED_PREFIXES = (
    "MOE_",
    "TPU_MOE_",
    "USE_MOE_",
    "TPU_PP_",
    "TPU_PCP_",
    "RAGGED_GATHER_",
)

LIBTPU_DOC = ["--xla_tpu_enable_diagnostic_coordinator=false"]
LIBTPU_GXD = LIBTPU_DOC + [  # b78ca1156's message, verbatim
    "--xla_tpu_use_minor_sharding_for_major_trivial_input=true",
    "--xla_tpu_ars_combiner_threshold_in_bytes=0",
    "--xla_tpu_enable_async_collective_merger=false",
    "--xla_enable_async_all_gather=true",
    "--xla_tpu_enable_sparse_core_collective_offload_all_gather=true",
    "--xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=true",
    "--xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes=1048576",
    "--xla_all_gather_latency_bound_threshold_in_bytes=0",
    "--xla_tpu_sparse_core_all_gather_latency_multiplier=100",
]
SCOFF_FLAGS = [
    "--xla_tpu_enable_offloading_scatter_to_sparsecore=false",
    "--xla_tpu_offload_gather_to_sparsecore=false",
    "--xla_tpu_enable_offloading_sort_to_sparsecore=false",
]
# env_override.py (b78ca1156) appends these unless LIBTPU_INIT_ARGS names them; the
# thresholds take SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES (0 = none) or the chip's VMEM
# size.
DEFAULT_FLAGS = ["--xla_tpu_use_dynamic_smem_negotiation=true"]
SC_THRESHOLD_FLAGS = [
    "--xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes",
    "--xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes",
]
HARNESS_KEYS = {
    "MOE",
    "FLAGS",
    "SCOFF",
    "XFLAGS",
    "MODEL",
    "W",
    "CONCS",
    "KV",
    "MNBT",
    "MAXSEQS",
    "LAYERS",
    "ATTN",
    "NODE_ORDER",
    "PROFILE",
    "PROFILE_OFF",
    "ACFG",
}
# --additional-config keys the harness writes itself (q38pb-prefill.exos.sh), which
# ACFG= may not give.
ACFG_HARNESS = {
    "tpu_online_fp8": "the online-FP8 targets of every arm",
    "model_plan": "PROFILE= and PROFILE_OFF=",
}
# PROFILE=: the overlay's model plan profiles (models/qwen3_5/__init__.py). The prefill
# profile's features (PREFILL_PROFILE_FEATURES there), each with the variables it stands
# in for and the value each takes when it agrees; the server warns that a feature that
# is on overrides a set variable that disagrees with it.
PROFILES = {"prefill": "qwen3.8-2.4t-prefill"}
PREFILL_FEATURES = {
    "fused_moe_ep_v2": {
        "USE_MOE_FUSED_EP_KERNEL": "1",
        "MOE_FUSED_EP_KERNEL_IMPL": "v2",
    },
    "fused_moe_ep_v2_sharded_plan": {"MOE_FUSED_EP_V2_SHARDED_PLAN": "1"},
    "fused_moe_ep_v2_height_rungs": {"MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE": "2"},
    "fused_moe_ep_v2_unfold_shared_expert": {"MOE_FUSED_EP_V2_FOLD_SHARED_EXPERT": "0"},
    "fused_moe_ep_w4a8": {"MOE_FUSED_EP_ENABLE_W4A8": "1"},
    "nvfp4_moe_requantize_block_size": {"MOE_REQUANTIZE_BLOCK_SIZE": "512"},
}
PREFILL_NVFP4_ONLY = {"fused_moe_ep_w4a8", "nvfp4_moe_requantize_block_size"}
REFUSED_ENV = {
    "LIBTPU_INIT_ARGS": "set libtpu flags with FLAGS=, XFLAGS= or SCOFF=1",
    "VLLM_CACHE_ROOT": "the harness gives every arm fresh compile caches",
    "TORCHINDUCTOR_CACHE_DIR": "the harness gives every arm fresh compile caches",
    "TPU_PP_LAZY_PUSH": "removed pipeline knob (b78ca1156 and main raise at startup)",
    "TPU_PP_DYNAMIC_CHUNKS": "removed pipeline knob "
    "(b78ca1156 and main raise at "
    "startup)",
    "TPU_PP_HANDOFF": "removed pipeline knob (b78ca1156 and main raise at startup)",
    "TPU_PP_RING_DEPTH": "removed pipeline knob (b78ca1156 and main raise at startup)",
}
# origin/main keeps these names only to refuse them at startup (tpu_platform.py
# check_and_update_config), so the overlay check would pass them; STACK=main refuses
# them here.
REFUSED_ENV_MAIN = {
    "USE_MOE_EP_KERNEL": "main refuses it at startup (the fused EP kernel is "
    "USE_MOE_FUSED_EP_KERNEL=1)",
    "TPU_MOE_TOPK_WEIGHTS_FLOAT32": "main refuses it at startup (an "
    "additional_config key there)",
    "TPU_MOE_PACKED_DISPATCH": "main refuses it at startup (an "
    "additional_config key there)",
    "USE_TPU_PCP_MANAGER": "main refuses it at startup "
    "(PcpManager is always used under "
    "PCP)",
}
TRUE = {"1", "true", "yes", "on"}


class PlanError(Exception):
    pass


def model_format(root, name):
    path = os.path.join(root, name, "config.json")
    try:
        with open(path) as fh:
            cfg = json.load(fh)
    except (OSError, ValueError) as e:
        raise PlanError(f"model {name}: cannot read {path}: {e}") from e
    q = cfg.get("quantization_config") or {}
    method = q.get("quant_method")
    if method == "fp8":
        return "fp8"
    if (
        method == "modelopt"
        and (q.get("quantization") or {}).get("quant_algo", q.get("quant_algo"))
        == "NVFP4"
    ):
        return "nvfp4"
    raise PlanError(
        f"model {name}: unsupported quantization_config quant_method={method!r}"
    )


def model_layers(root, name):
    """num_hidden_layers of a model directory's config (text_config first when
    present)."""
    with open(os.path.join(root, name, "config.json")) as fh:
        cfg = json.load(fh)
    return int(cfg.get("text_config", cfg)["num_hidden_layers"])


def overlay_literals(src_root, pattern):
    """String literals matching `pattern` in SRC_ROOT/vllm_torchtpu/**/*.py."""
    base = os.path.join(src_root, "vllm_torchtpu")
    if not os.path.isdir(base):
        raise PlanError(f"--src-root {src_root}: no vllm_torchtpu/ under it")
    pat = re.compile(rf"""["']({pattern})["']""")
    names = set()
    for d, dirs, files in os.walk(base):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        for f in files:
            if f.endswith(".py"):
                with open(os.path.join(d, f), errors="replace") as fh:
                    names.update(pat.findall(fh.read()))
    return names


def overlay_env_names(src_root):
    """Upper-case string literals in the overlay: the environment variable names the
    tree reads."""
    return overlay_literals(src_root, r"[A-Z][A-Z0-9_]{2,}")


def overlay_config_keys(src_root):
    """Lower-case identifier literals in the overlay: the --additional-config keys the
    tree can read among them."""
    return overlay_literals(src_root, r"[a-z][a-z0-9_]{2,}")


def additional_config(k, spec, text, config_keys):
    """ACFG=key:value,... as a dict: each value JSON where it parses, else a string."""
    out = {}
    for item in [t for t in text.split(",") if t]:
        key, sep, value = item.partition(":")
        if not sep or not re.fullmatch(r"[a-z][a-z0-9_]*", key):
            raise PlanError(
                f"arm {k} ({spec}): ACFG item {item!r} is not key:value with a "
                "lower-case key"
            )
        if key in ACFG_HARNESS:
            raise PlanError(
                f"arm {k} ({spec}): ACFG {key}: the harness writes it "
                f"({ACFG_HARNESS[key]})"
            )
        if key in out:
            raise PlanError(f"arm {k} ({spec}): ACFG {key} given twice")
        if config_keys is not None and key not in config_keys:
            raise PlanError(
                f"arm {k} ({spec}): ACFG {key}: no overlay source names it (typo, or "
                "another tree's key)"
            )
        try:
            out[key] = json.loads(value)
        except ValueError:
            out[key] = value
    return out


def stage_gate_refusal(src_root):
    """Why the overlay refuses PP stages of several devices (PP x PCP), or None.
    origin/main since #4729 has `_serves_stages_of_several_devices` in
    platforms/pp_validation.py return False; the frontier branch checks the installed
    torch_tpu there instead. Trees without the function (b78) gate on torch_tpu
    alone."""
    import ast

    path = os.path.join(src_root, "vllm_torchtpu", "platforms", "pp_validation.py")
    try:
        with open(path) as fh:
            tree = ast.parse(fh.read())
    except (OSError, SyntaxError) as e:
        return f"cannot read {path}: {e}"
    for node in tree.body:
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "_serves_stages_of_several_devices"
        ):
            body = [
                b
                for b in node.body
                if not (isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant))
            ]
            if (
                len(body) == 1
                and isinstance(body[0], ast.Return)
                and isinstance(body[0].value, ast.Constant)
                and body[0].value.value is False
            ):
                return (
                    "the overlay refuses pipeline stages of several devices at startup "
                    "(pp_validation._serves_stages_of_several_devices returns "
                    "False, origin/main since #4729); "
                    "carry the stage-gate commit (BRANCH_TRACKER row 0)"
                )
    return None


def overlay_profiles(src_root):
    """The PROFILES names whose profile the overlay's models/qwen3_5/__init__.py
    defines."""
    path = os.path.join(src_root, "vllm_torchtpu", "models", "qwen3_5", "__init__.py")
    try:
        with open(path) as fh:
            text = fh.read()
    except OSError:
        return set()
    return {
        k
        for k, v in PROFILES.items()
        if re.search(rf'^PREFILL_PROFILE = "{re.escape(v)}"$', text, re.M)
    }


def env_agrees(value, want):
    """Whether an environment value says what a profile feature's variable value `want`
    says."""
    if want in ("0", "1"):
        return (value.strip().lower() in TRUE) == (want == "1")
    return value.strip() == want


def gmm_block_fixed(src_root):
    """Whether the overlay's gmm_v2 keeps its activation block within one weight scale
    block (the frontier branch's fix of the lhs-block-512 scale bug)."""
    path = os.path.join(src_root, "vllm_torchtpu", "kernels", "megablox", "gmm_v2.py")
    try:
        return "min(512, block_size)" in open(path).read()
    except OSError:
        return False


def ints(text, what, sep):
    out = []
    for tok in [t for t in text.split(sep) if t]:
        if not re.fullmatch(r"[1-9][0-9]*", tok):
            raise PlanError(f"{what}: {tok!r} is not a positive integer")
        if int(tok) not in out:
            out.append(int(tok))
    if not out:
        raise PlanError(f"{what}: empty")
    return out


def one_int(text, what):
    if not re.fullmatch(r"[1-9][0-9]*", text):
        raise PlanError(f"{what}: {text!r} is not a positive integer")
    return int(text)


def flag_name(tok):
    return tok.split("=", 1)[0]


def cell_n(c, a):
    n = max(a.nmin, a.nmult * c)
    return (n + 7) // 8 * 8  # gen_case4.py spreads the requests over 8 prefixes


def plan_arm(k, spec, a, model_dirs, fmts, names=None):
    warns = []
    fields = spec.split("@")
    layout, rest = fields[0], fields[1:]
    if layout not in LAYOUTS:
        raise PlanError(
            f"arm {k} ({spec}): unknown layout {layout!r} (known: {', '.join(LAYOUTS)})"
        )
    label = ""
    if rest and "=" not in rest[0]:
        label, rest = rest[0], rest[1:]
        if not re.fullmatch(r"[A-Za-z0-9._-]+", label):
            raise PlanError(
                f"arm {k} ({spec}): label {label!r} may only use A-Z a-z 0-9 . _ -"
            )
    keys, env = {}, {}
    for f in rest:
        m = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)=(.*)", f)
        if not m:
            raise PlanError(f"arm {k} ({spec}): {f!r} is not KEY=VALUE")
        key, val = m.groups()
        if not re.fullmatch(r"[A-Z_][A-Z0-9_]*", key):
            raise PlanError(f"arm {k} ({spec}): key {key!r} must be upper case")
        if key in keys or key in env:
            raise PlanError(f"arm {k} ({spec}): {key} given twice")
        if key in HARNESS_KEYS:
            keys[key] = val
        elif key in REFUSED_ENV:
            raise PlanError(f"arm {k} ({spec}): {key} refused: {REFUSED_ENV[key]}")
        elif a.stack == "main" and key in REFUSED_ENV_MAIN:
            raise PlanError(f"arm {k} ({spec}): {key} refused: {REFUSED_ENV_MAIN[key]}")
        else:
            env[key] = val
    pp, pcp, tp, mnbt, kv, hosts = LAYOUTS[layout]
    if hosts != a.nhost:
        raise PlanError(
            f"arm {k} ({spec}): layout {layout} needs {hosts} hosts, this "
            f"slice has {a.nhost}"
        )
    if pp > 1 and tp > 1:
        raise PlanError(
            f"arm {k} ({spec}): this tree refuses TP inside a pipeline stage "
            f"(PP{pp} x TP{tp})"
        )
    if pp > 1 and pcp > 1 and getattr(a, "stage_gate", None):
        raise PlanError(f"arm {k} ({spec}): PP{pp} x PCP{pcp}: {a.stage_gate}")
    order = list(range(hosts))
    # Who owns the order when a stage of several hosts turns out not to be a chip box
    # (the script's boot check): the harness for the default worker order and for auto
    # (restart once in placement.py's order), nobody for an explicit order (the arm is
    # skipped).
    order_src = (
        "auto"
        if keys.get("NODE_ORDER") == "auto"
        else "explicit"
        if "NODE_ORDER" in keys
        else "default"
    )
    if keys.get("NODE_ORDER") == "auto":
        order = ["auto"]
    elif "NODE_ORDER" in keys:
        toks = keys["NODE_ORDER"].split(",")
        if (
            not all(re.fullmatch(r"[0-9]+", t) for t in toks)
            or sorted(int(t) for t in toks) != order
        ):
            raise PlanError(
                f"arm {k} ({spec}): NODE_ORDER={keys['NODE_ORDER']} must list "
                f"each worker 0..{hosts - 1} "
                "once, comma-separated"
            )
        order = [int(t) for t in toks]
        if order[0] != 0:
            raise PlanError(
                f"arm {k} ({spec}): NODE_ORDER must start with worker 0 (node "
                f"rank 0 runs the API server, "
                "the rendezvous store and host 0's client)"
            )
    model = keys.get("MODEL", model_dirs[0])
    if model not in model_dirs:
        raise PlanError(
            f"arm {k} ({spec}): MODEL={model} is not one of {' '.join(model_dirs)}"
        )
    fmt = fmts[model]
    full_layers = model_layers(a.models_root, model)
    layers = one_int(keys["LAYERS"], f"arm {k} LAYERS") if "LAYERS" in keys else 0
    if layers and not pp <= layers < full_layers:
        raise PlanError(
            f"arm {k} ({spec}): LAYERS={layers} must be in [{pp}, "
            f"{full_layers - 1}] (omit it for all layers)"
        )
    # FP8 experts fit when the per-core expert bytes are at most the 92-layer, 8-host
    # (EP64) amount.
    if fmt == "fp8" and (layers or full_layers) * 8 > 92 * hosts:
        raise PlanError(
            f"arm {k} ({spec}): FP8 experts of {layers or full_layers} layers "
            f"do not fit {4 * hosts} chips "
            f"(at most {92 * hosts // 8} layers; about 69 GiB per core at 92 "
            f"layers on 16 chips)"
        )
    profile = keys.get("PROFILE", "")
    profile_off = [t for t in keys.get("PROFILE_OFF", "").split(",") if t]
    if profile:
        if profile not in PROFILES:
            raise PlanError(
                f"arm {k} ({spec}): PROFILE={profile} (known: {', '.join(PROFILES)})"
            )
        if a.stack != "main":
            raise PlanError(
                f"arm {k} ({spec}): PROFILE={profile} needs STACK=main (the "
                f"profile is a main-stack overlay "
                "commit)"
            )
        if "MOE" in keys:
            raise PlanError(
                f"arm {k} ({spec}): PROFILE={profile} replaces the MoE env "
                f"preset; drop MOE= (PROFILE_OFF "
                "hands a profile setting back to its variable)"
            )
        if tp != 1 or pcp == 1:
            raise PlanError(
                f"arm {k} ({spec}): PROFILE={profile} serves PCP stages at TP1 "
                f"(the server refuses others at "
                f"startup); {layout} is PCP{pcp} x TP{tp}"
            )
        unknown = [
            t
            for t in profile_off
            if t not in PREFILL_FEATURES or t == "fused_moe_ep_v2"
        ]
        if unknown:
            raise PlanError(
                f"arm {k} ({spec}): PROFILE_OFF names {', '.join(unknown)}; valid: "
                f"{', '.join(f for f in PREFILL_FEATURES if f != 'fused_moe_ep_v2')} "
                "(an arm without fused EP is MOE=gmm)"
            )
        if names is not None and profile not in getattr(a, "overlay_profiles", set()):
            raise PlanError(
                f"arm {k} ({spec}): the overlay's models/qwen3_5/__init__.py has no "
                f'PREFILL_PROFILE = "{PROFILES[profile]}" (wrong overlay)'
            )
    elif profile_off:
        raise PlanError(f"arm {k} ({spec}): PROFILE_OFF needs PROFILE=")
    moe = "profile" if profile else keys.get("MOE", "v2")
    presets = {
        "v2": MOE_V2 if a.stack == "b78" else MOE_V2_MAIN,
        "adaptive": MOE_ADAPTIVE,
        "gmm": MOE_GMM,
        "profile": {},
    }
    if moe not in presets:
        raise PlanError(f"arm {k} ({spec}): MOE={moe} (known: v2, adaptive, gmm)")
    moe_env = dict(presets[moe])
    if moe == "v2" and fmt == "nvfp4":
        moe_env["MOE_REQUANTIZE_BLOCK_SIZE"] = "512"
    ports = dict(MOE_V2_MAIN_PORTS) if moe == "v2" and a.stack == "main" else {}
    if ports and tp == 1:
        ports[FOLD_VAR] = "0"
    if profile:
        on = {
            f: v
            for f, v in PREFILL_FEATURES.items()
            if f not in profile_off and not (fmt == "fp8" and f in PREFILL_NVFP4_ONLY)
        }
        for var, val in env.items():
            for feature, wants in on.items():
                if var in wants and not env_agrees(val, wants[var]):
                    warns.append(
                        f"{var}={val}: the profile wins ({feature} is on, so "
                        f"the server warns that it "
                        f"overrides the variable); hand it back with "
                        f"PROFILE_OFF={feature}"
                    )
        if fmt == "fp8" and "MOE_REQUANTIZE_BLOCK_SIZE" in env:
            raise PlanError(
                f"arm {k} ({spec}): with FP8 experts the prefill profile "
                f"refuses MOE_REQUANTIZE_BLOCK_SIZE "
                "at startup (block scales make fused v2 refuse every layer)"
            )
        # Fused v2 serves 4-bit experts only as W4A8: handing W4A8 back to an unset
        # variable arms no layer, and the fused gate would skip every cell after a full
        # boot.
        if (
            fmt == "nvfp4"
            and "fused_moe_ep_w4a8" in profile_off
            and not env_agrees(env.get("MOE_FUSED_EP_ENABLE_W4A8", "0"), "1")
        ):
            raise PlanError(
                f"arm {k} ({spec}): PROFILE_OFF=fused_moe_ep_w4a8 on NVFP4 "
                f"experts leaves fused EP v2 "
                "unarmed (it serves 4-bit experts only as W4A8), so every cell "
                "would be skipped after the "
                "boot; add MOE_FUSED_EP_ENABLE_W4A8=1 (the off list's A/B) or "
                "run MOE=gmm"
            )
        nvfp4_only_off = [t for t in profile_off if t in PREFILL_NVFP4_ONLY]
        if fmt == "fp8" and nvfp4_only_off:
            warns.append(
                f"PROFILE_OFF={','.join(nvfp4_only_off)}: the profile turns "
                f"these NVFP4-only features on only "
                "for NVFP4 experts, so on FP8 experts listing them has no effect"
            )
    acfg = additional_config(
        k, spec, keys.get("ACFG", ""), getattr(a, "overlay_config_keys", None)
    )
    attn = keys.get("ATTN", "default")
    if attn not in ATTN_PRESETS:
        raise PlanError(
            f"arm {k} ({spec}): ATTN={attn} (known: {', '.join(ATTN_PRESETS)})"
        )
    if attn != "default" and a.stack != "main":
        raise PlanError(
            f"arm {k} ({spec}): ATTN={attn} needs the PCP attention KV-block "
            f"switches, which only the "
            "STACK=main frontier branch carries (omit ATTN on b78)"
        )
    attn_env = dict(ATTN_PRESETS[attn])
    if names is not None:
        for var in [v for v in ports if v not in names]:
            del ports[var]
            warns.append(
                f"{var}: the overlay does not read it (port not in the tree), "
                "so the v2 preset leaves it unset"
            )
        missing = [
            v
            for v in {**moe_env, **attn_env}
            if v.startswith(GATED_PREFIXES) and v not in names
        ]
        if missing:
            raise PlanError(
                f"arm {k} ({spec}): the overlay does not read "
                f"{', '.join(missing)} (MOE={moe} ATTN={attn} "
                f"on STACK={a.stack}): wrong STACK or overlay"
            )
        unknown = [v for v in env if v.startswith(GATED_PREFIXES) and v not in names]
        if unknown:
            raise PlanError(
                f"arm {k} ({spec}): nothing in the overlay reads {', '.join(unknown)} "
                "(typo or removed knob)"
            )
    full_env = {**moe_env, **ports, **attn_env, **env}
    unset_vars = MOE_VARS if a.stack == "b78" else MOE_VARS_MAIN + ATTN_VARS
    unset = [v for v in unset_vars if v not in full_env]
    impl = full_env.get("MOE_FUSED_EP_KERNEL_IMPL")
    if fmt == "fp8" and impl == "adaptive":
        raise PlanError(
            f"arm {k} ({spec}): the adaptive fused MoE rejects Qwen3.8 FP8 "
            f"experts at boot "
            "(2 W1 + 1 W2 weight slots need >= 80 MiB VMEM); use MOE=v2 or MOE=gmm"
        )
    if fmt == "fp8" and impl == "v2" and "MOE_REQUANTIZE_BLOCK_SIZE" in full_env:
        raise PlanError(
            f"arm {k} ({spec}): with FP8 experts MOE_REQUANTIZE_BLOCK_SIZE "
            f"must be absent under fused "
            "v2 (any value makes it refuse the experts and silently run GMM)"
        )
    if (
        fmt == "nvfp4"
        and impl == "v2"
        and full_env.get("MOE_FUSED_EP_ENABLE_W4A8", "").lower() not in TRUE
    ):
        warns.append(
            "NVFP4 without MOE_FUSED_EP_ENABLE_W4A8 runs GMM W4A16, not fused v2"
        )
    if (
        fmt == "nvfp4"
        and impl is None
        and not profile
        and "MOE_REQUANTIZE_BLOCK_SIZE" not in full_env
    ):
        warns.append(
            "NVFP4 on GMM without MOE_REQUANTIZE_BLOCK_SIZE keeps FP32 "
            "block-16 expert scales "
            "(~17 GiB per core more than block 512)"
        )
    if full_env.get("MOE_REQUANTIZE_BLOCK_SIZE") == "256" and not getattr(
        a, "gmm_block_fixed", False
    ):
        warns.append(
            "MOE_REQUANTIZE_BLOCK_SIZE=256 reaches the gmm_v2 lhs-block-512 "
            "scale bug through the "
            "online-FP8 shared expert (numerics only; the overlay lacks the "
            "gmm_v2 activation-block fix)"
        )
    flags = keys.get("FLAGS", "gxd")
    if flags not in ("gxd", "doc"):
        raise PlanError(f"arm {k} ({spec}): FLAGS={flags} (known: gxd, doc)")
    libtpu = list(LIBTPU_GXD if flags == "gxd" else LIBTPU_DOC)
    scoff = keys.get("SCOFF", "0")
    if scoff not in ("0", "1"):
        raise PlanError(f"arm {k} ({spec}): SCOFF={scoff} (0 or 1)")
    extra = (SCOFF_FLAGS if scoff == "1" else []) + [
        t for t in keys.get("XFLAGS", "").split(",") if t
    ]
    for tok in extra:
        if not re.fullmatch(r"--[A-Za-z0-9_]+(=\S*)?", tok):
            raise PlanError(
                f"arm {k} ({spec}): libtpu flag {tok!r} is not --name[=value]"
            )
        names = [flag_name(t) for t in libtpu]
        if flag_name(tok) in names:
            libtpu[names.index(flag_name(tok))] = tok
            warns.append(f"{tok} replaces the preset's value")
        else:
            libtpu.append(tok)
    sc = full_env.get("SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES", a.sc_offload)
    expect = list(libtpu)
    names = {flag_name(t) for t in libtpu}
    for tok in DEFAULT_FLAGS:
        if flag_name(tok) not in names:
            expect.append(tok)
    if sc not in ("", "0", "auto"):
        expect += [f"{f}={sc}" for f in SC_THRESHOLD_FLAGS if f not in names]
    workloads = keys["W"].split(",") if "W" in keys else a.workloads.split()
    if (
        not workloads
        or any(w not in ("w1", "w2") for w in workloads)
        or len(set(workloads)) != len(workloads)
    ):
        raise PlanError(
            f"arm {k} ({spec}): workloads {workloads} (w1 and/or w2, each once)"
        )
    concs = (
        ints(keys["CONCS"], f"arm {k} CONCS", ",")
        if "CONCS" in keys
        else ints(a.concs, "CONCS", " ")
    )
    kv = one_int(keys["KV"], f"arm {k} KV") if "KV" in keys else kv
    mnbt = one_int(keys["MNBT"], f"arm {k} MNBT") if "MNBT" in keys else mnbt
    maxseqs = (
        one_int(keys["MAXSEQS"], f"arm {k} MAXSEQS") if "MAXSEQS" in keys else a.maxseqs
    )
    if mnbt < 512 * pcp:
        raise PlanError(
            f"arm {k} ({spec}): MNBT={mnbt} < 512 x PCP{pcp} (PCP rank-local "
            f"buckets are 512-multiples)"
        )
    if mnbt % (512 * pcp):
        warns.append(f"MNBT={mnbt} is not a multiple of 512 x PCP{pcp}")
    if a.stack == "b78" and mnbt // pcp // tp > 12288:
        warns.append(
            f"{mnbt // pcp // tp} tokens per MoE shard: fused v2's combine "
            f"kernel (no SMEM gate in this tree) "
            "fails to compile above ~12K"
        )
    if max(concs) > maxseqs:
        warns.append(
            f"concurrency {max(concs)} > --max-num-seqs {maxseqs}: the excess "
            f"requests queue"
        )
    if "w1" in workloads and a.client != "ids":
        raise PlanError(
            f"arm {k} ({spec}): W1 prompts are token ids, which only CLIENT=ids sends"
        )
    name = layout + (f"-{label}" if label else "")
    return (
        {
            "A_SPEC": spec,
            "A_NAME": name,
            "A_LAYOUT": layout,
            "A_LABEL": label,
            "A_PP": pp,
            "A_PCP": pcp,
            "A_TP": tp,
            "A_HOSTS": hosts,
            "A_MNBT": mnbt,
            "A_KV": kv,
            "A_MAXSEQS": maxseqs,
            "A_MODEL": model,
            "A_LAYERS": layers,
            "A_SERVE_MODEL": f"{model}-L{layers}" if layers else model,
            "A_FMT": fmt,
            "A_MOE": moe,
            "A_FLAGS": flags,
            "A_SCOFF": scoff,
            "A_W": " ".join(workloads),
            "A_CONCS": " ".join(map(str, concs)),
            "A_LIBTPU": " ".join(libtpu),
            "A_ATTN": attn,
            "A_NODE_ORDER": " ".join(map(str, order)),
            "A_NODE_ORDER_SRC": order_src,
            "A_PROFILE": profile,
            "A_PROFILE_OFF": ",".join(profile_off),
            "A_ACFG": json.dumps(acfg, separators=(",", ":")) if acfg else "",
        },
        full_env,
        unset,
        expect,
        warns,
    )


def main():
    ap = argparse.ArgumentParser()
    for opt in (
        "arms",
        "models-root",
        "models",
        "workloads",
        "concs",
        "client",
        "out",
        "sc-offload",
    ):
        ap.add_argument(f"--{opt}", required=True)
    for opt in ("nhost", "nmult", "nmin", "maxseqs", "prof", "prof-conc"):
        ap.add_argument(f"--{opt}", type=int, required=True)
    ap.add_argument("--stack", choices=("b78", "main"), default="b78")
    ap.add_argument("--src-root", default="")
    a = ap.parse_args()
    try:
        names = overlay_env_names(a.src_root) if a.src_root else None
        a.stage_gate = stage_gate_refusal(a.src_root) if a.src_root else None
        a.gmm_block_fixed = gmm_block_fixed(a.src_root) if a.src_root else False
        a.overlay_profiles = overlay_profiles(a.src_root) if a.src_root else set()
        a.overlay_config_keys = overlay_config_keys(a.src_root) if a.src_root else None
        arms = a.arms.split()
        if not arms:
            raise PlanError("ARMS is empty")
        model_dirs = a.models.split()
        if not model_dirs:
            raise PlanError("no model directories")
        fmts = {m: model_format(a.models_root, m) for m in model_dirs}
        plans = [plan_arm(k, s, a, model_dirs, fmts, names) for k, s in enumerate(arms)]
        names = [p["A_NAME"] for p, *_ in plans]
        dups = sorted({n for n in names if names.count(n) > 1})
        if dups:
            raise PlanError(
                f"arm names must be unique (label a repeat: LAYOUT@LABEL): "
                f"{' '.join(dups)}"
            )
        cells = {"w2": set(), "w1": set()}
        for p, *_ in plans:
            for w in p["A_W"].split():
                cells[w].update(int(c) for c in p["A_CONCS"].split())
        if a.prof and a.prof_conc not in cells["w2"]:
            raise PlanError(
                f"PROF=1 needs PROF_CONC={a.prof_conc} among the W2 "
                f"concurrencies {sorted(cells['w2'])}"
            )
    except PlanError as e:
        print(f"PLAN_ERROR {e}", flush=True)
        sys.exit(2)
    os.makedirs(a.out, exist_ok=True)
    with open(f"{a.out}/arms.count", "w") as f:
        f.write(f"{len(plans)}\n")
    for w, cs in cells.items():
        with open(f"{a.out}/cells.{w}", "w") as f:
            f.write(" ".join(f"{c}:{cell_n(c, a)}" for c in sorted(cs)) + "\n")
    for k, (p, env, unset, expect, warns) in enumerate(plans):
        with open(f"{a.out}/arm{k}.sh", "w") as f:
            for key, val in p.items():
                f.write(f"{key}={shlex.quote(str(val))}\n")
        with open(f"{a.out}/arm{k}.env", "w") as f:
            f.writelines(f"{key}={val}\n" for key, val in env.items())
            f.write(f"LIBTPU_INIT_ARGS={p['A_LIBTPU']}\n")
        with open(f"{a.out}/arm{k}.unset", "w") as f:
            f.writelines(f"{v}\n" for v in unset)
        with open(f"{a.out}/arm{k}.flags", "w") as f:
            f.writelines(f"{t}\n" for t in expect)
        print(
            f"PLAN arm={k} name={p['A_NAME']} layout={p['A_LAYOUT']} "
            f"pp={p['A_PP']} pcp={p['A_PCP']} "
            f"tp={p['A_TP']} hosts={p['A_HOSTS']} model={p['A_MODEL']} "
            f"fmt={p['A_FMT']} moe={p['A_MOE']} "
            f"flags={p['A_FLAGS']} scoff={p['A_SCOFF']} attn={p['A_ATTN']} "
            f"node_order={','.join(p['A_NODE_ORDER'].split())} "
            f"node_order_src={p['A_NODE_ORDER_SRC']} "
            f"mnbt={p['A_MNBT']} kv={p['A_KV']} "
            f"maxseqs={p['A_MAXSEQS']} w={','.join(p['A_W'].split())} "
            f"concs={','.join(p['A_CONCS'].split())} "
            f"env={' '.join(f'{k2}={v}' for k2, v in env.items()) or '-'} "
            f"unset={','.join(unset) or '-'} "
            + (
                f"profile={p['A_PROFILE']} profile_off={p['A_PROFILE_OFF'] or '-'} "
                if p["A_PROFILE"]
                else ""
            )
            + (f"acfg={p['A_ACFG']} " if p["A_ACFG"] else "")
            + f"libtpu={p['A_LIBTPU']}",
            flush=True,
        )
        for w in warns:
            print(f"PLAN_WARN arm={k} name={p['A_NAME']}: {w}", flush=True)
    for w, cs in cells.items():
        print(
            f"PLAN_CELLS {w} "
            f"{' '.join(f'{c}:{cell_n(c, a)}' for c in sorted(cs)) or '-'}",
            flush=True,
        )


if __name__ == "__main__":
    main()
