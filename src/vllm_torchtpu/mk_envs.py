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
"""Switches of the decode megakernel and the tooling it reads.

The decode megakernel (runner/mk_engine.py), the decode-step capture
(runner/mk_capture.py), the per-step record (runner/step_record.py), the
per-step host phases (runner/host_phases.py) and the HBM account
(worker/hbm_account.py) read their switches here. Every other
name reads through to `vllm_torchtpu.envs`, so `mk_envs.TPU_DCP_...` is
`envs.TPU_DCP_...`.

These are declared apart from envs.py because traced layer code calls
functions of envs.py (`envs.bucket_gate_edge` in cp_mla_attention.py), so
envs.py is among the files Dynamo traces and vLLM hashes the text of every
traced file into each program's compile key: a line added there moves the key
of every program. The compile key takes these switches only on a start that
arms the megakernel or the capture (`armed()`,
compilation/tpu_compiler.compute_tpu_compilation_hash), so a start with both
off keeps the key of the tree without them.
"""

import functools
import os
from typing import TYPE_CHECKING, Any

from vllm_torchtpu import envs as _envs
from vllm_torchtpu.envs import env_bool, env_int, env_nonnegative_int, env_str

if TYPE_CHECKING:
    TPU_HBM_ACCOUNT: bool = False
    TPU_HBM_ACCOUNT_DETAIL_RANKS: str = "0,8"
    TPU_EVICT_PROGRAMS_AFTER_LOAD: bool = False
    TPU_MK_CAPTURE: bool = False
    CDK_OUTPUT_DIR: str | None = None
    TPU_MK_CAPTURE_FALLBACK_DIR: str | None = None
    TPU_MK_CAPTURE_ROWS: int = 0
    TPU_MK_CAPTURE_LAYERS: str = ""
    TPU_MK_READBACK_ROWS_ALL: bool = True
    TPU_MK_READBACK_PLACEMENT: bool = False
    TPU_MK_READBACK_SENTINEL: str = ""
    TPU_MK_RO_DIGEST: bool = False
    TPU_MK_CHAIN_RUNS: str = ""
    VLLM_TPU_STEP_RECORD: int = 0
    VLLM_TPU_HOST_PHASES: int = 0
    TPU_MK_ENGINE: bool = False
    TPU_MK_ENGINE_ROWS: str = "128"
    TPU_MK_ENGINE_CTX_CAP: int = 131072
    TPU_MK_ENGINE_OP: str = "standin"
    TPU_MK_ENGINE_OFF: bool = False
    TPU_MK_ENGINE_LOG_EVERY: int = 2000
    # "derived": the megakernel arm's token buckets from stock's and the op's
    # step times (platforms/tpu_platform._mk_arm_buckets, design 23.5) and the
    # decode capped at the largest bucket's requests; "": stock's list.
    TPU_MK_ENGINE_BUCKETS: str = ""
    # With TPU_MK_ENGINE_BUCKETS: the op's engine step time by bucket and
    # stock's ("rows:ms,..."; stock's default mk_tables.STOCK_D127_MS).
    TPU_MK_ENGINE_OP_MS: str = ""
    TPU_MK_ENGINE_STOCK_MS: str = ""
    TPU_MK_PROGRAM_ROOT: str = ""
    TPU_MK_PROGRAM_CONFIG: str = ""
    TPU_MK_PROGRAM_OPROJ: str = ""
    # The cut op's index page writer: "program" (serving-roofline
    # dsa_pagewrite.page_write) or "stock" (kv_cache_append.scatter_rows).
    TPU_MK_CUT_WRITER: str = "program"
    # Folder or gs:// prefix the cut op keeps its lowered step in, by a hash
    # of what the module depends on ("": <TPU_MK_PROGRAM_ROOT>/export, which
    # a --map-dir job holds only for the pod's life; "off": none).
    TPU_MK_CUT_EXPORT: str = ""
    # The cut op outside the step model's compiled graph: vLLM splits the
    # graph at it and it runs eagerly as a module of its own. Inlined into
    # the step's module, its ~0.9 GB module costs every worker ~100 GB of host
    # memory to lower.
    TPU_MK_CUT_SPLIT: bool = True
    # With TPU_MK_CUT_SPLIT: the index pools donated to the eager op and their
    # handles rebound to its outputs, not copied back from fresh outputs.
    TPU_MK_CUT_REBIND: bool = False
    # The cut op's read-back (design 23.2 check 4) on this many admitted
    # megakernel steps: the engine's pool tensors at the step's write rows
    # against the staged rows, their addresses, the entry rows and free HBM.
    TPU_MK_CUT_READBACK: int = 0
    # After every admitted cut step, the own-token patch's flags (one a
    # patching kind) read with the union's flags (one TP all-gather, checked
    # on the step's sampled-token copy, mk_engine.attach_host_read); a raised
    # one on any rank stops the engine, naming the kind, layer, rank and the
    # request whose first tile the step's records lack.
    TPU_MK_CUT_OWN_FLAGS: bool = True
    # Every megakernel step checks the op's tables against the step's
    # positions and the engine's write rows on the device
    # (mk_tables.check_counts, MkEngine.status()["table_checks"]); 0 leaves
    # the check and the write rows out of the step.
    TPU_MK_CUT_TABLE_CHECK: bool = True
    # The cut op's rotary table packed two positions to a 128-word row
    # (rot 64), so the step's row gather reads it in the layout it is laid in
    # instead of relaying the whole [positions, 64] table every step.
    TPU_MK_CUT_ROTARY_PACK: bool = True
    # The cut op's rotary table in bf16, the dtype of the engine's cache, at
    # half the bytes of the float32 table; the fill rounds the trig to bf16,
    # so the step reads the same values either way.
    TPU_MK_CUT_ROTARY_BF16: bool = False
    # The engine tensors the cut step takes in place (Serve.role "engine"):
    # at bind, each one's digest against the step's own lay of it
    # (Serve.engine_lay), a bind refused on a difference; after the op's
    # first call and in the adapter's status, each engine source still the
    # bound tensor. Host-side only: no compiled graph reads it.
    TPU_MK_ENGINE_CHECK: bool = True
    # The stacked scale copies' check's control (CutOp.scale_check):
    # "<operand>:<row>" lays that row off the engine's by one at bind, so the
    # bind must refuse it; empty for none.
    TPU_MK_SCALE_PLANT: str = ""
    # A non-finite value planted on the served path for the row quarantine's
    # rehearsals (runner/mk_plant.py): "step=<n>,req=<i>,form=entry|pool"
    # with, for entry, "value=nan|+inf|-inf|big" and, for pool,
    # "pools=latent|index|latent+index", "block=full|<j>", "layers=<a>[-<b>]"
    # and "members=<m>[+<m>...]"; empty for none. Host-side writes around the
    # step's forward: no compiled graph reads it.
    TPU_MK_PLANT: str = ""
    # The row quarantine's bind asserts the checkpoint's activation bound on
    # the weights as loaded (spec-rowquar I11); 0 skips the assert, for a
    # rehearsal whose engine holds no checkpoint (logged at bind). A served
    # key of record runs with it on. Host-side at bind: no compiled graph
    # reads it.
    TPU_MK_QUAR_BOUND: bool = True
    # The cut op's call goes straight to the kernel torch_tpu registered for
    # the bound module (its fingerprint, output shapes and devices taken at
    # the first call), without hashing and validating every operand a call.
    TPU_MK_CUT_FAST_CALL: bool = True
    # The step flags' check (mk_engine._flags_check) runs where the step's
    # sampled tokens are released (AsyncTPUModelRunnerOutput.get_output: the
    # worker's output thread under async scheduling), not in the first wait
    # on the token copy, which is often the next step's own on the step
    # thread; 0 checks them in that first wait.
    TPU_MK_CUT_FLAGS_AT_RELEASE: bool = True
    # Stage 2 of the row quarantine (core/row_quarantine.py): a request the
    # kernel quarantines is ended alone with an error and the engine serves
    # on, where the engine core and every worker show its conditions; else,
    # and off, a quarantined row stops the engine. Host only.
    TPU_MK_QUAR_STAGE2: bool = False
    # After an admitted step's call (no read-back), hold the host until the device
    # has finished the step, the op included, so the piece after the op is
    # launched only once the op has ended.
    TPU_MK_CUT_HOLD_AFTER: bool = False
    # The first this many admitted steps without a read-back: each rank logs
    # (MK_LAUNCH) the wall time of the step's call, of its return and, with
    # TPU_MK_CUT_HOLD_AFTER, of the hold's end.
    TPU_MK_CUT_LAUNCH_LOG: int = 0
    # The cut op's first call (its module's compile) runs in at most this many
    # of a host's processes at once, each first returning freed host memory to
    # the system; 0 lets every process compile at once.
    TPU_MK_CUT_COMPILE_SLOTS: int = 0
    # At the cut op's first call each rank logs where its operands sit in HBM:
    # one line with the weight and expert operands' counts off 4 KiB and 2 MiB
    # boundaries, held as views of a larger buffer and laid otherwise than the
    # default layout, and every operand's shape, strides, device layout, address,
    # size and storage in CDK_OUTPUT_DIR/mk-operand-spans-r<rank>.json.
    TPU_MK_CUT_ADDR_LOG: bool = False
    # With TPU_MK_CUT_ADDR_LOG: the cut op's routed-expert operands of these
    # layers are copied to the host at its first call and laid again from there
    # (same values, the default layout, a new allocation), and every call takes
    # those in place of the engine's tensors. Empty: none.
    TPU_MK_CUT_FRESH_LAYERS: list[int] = []
    # After the cut op's first call: the HBM read meter
    # (kernels/experimental/stream_meter.py) on the engine's routed-expert
    # tensors of layer TPU_MK_CUT_METER_LAYER, whole experts from w13 and
    # [inter, 256] windows from w2, on every rank at once, on the first chip's
    # two ranks alone and on rank 0 alone; a line a rank and arm (MK_METER) and
    # CDK_OUTPUT_DIR/mk-meter-r<rank>.json.
    TPU_MK_CUT_METER: bool = False
    TPU_MK_CUT_METER_LAYER: int = 40
    # After the cut op's first call: one decode MoE layer as a kernel of its
    # own, from the file at this path (moe_item.py, the file the runner runs),
    # over the engine's routed-expert tensors of TPU_MK_CUT_MOEITEM_LAYER on a
    # mesh of the 16 ranks, with the step's rows, router weight and picks from
    # the npz at TPU_MK_CUT_MOEITEM_ROUTE; each arm of TPU_MK_CUT_MOEITEM_ARMS
    # (routing "cap" or "p<touched>", "-<piece>" cuts) timed at each inner count
    # of TPU_MK_CUT_MOEITEM_INNER; a line a rank and arm (MK_MOEITEM) and
    # CDK_OUTPUT_DIR/mk-moeitem-r<rank>.json. Empty: off.
    TPU_MK_CUT_MOEITEM: str = ""
    TPU_MK_CUT_MOEITEM_ROUTE: str = ""
    TPU_MK_CUT_MOEITEM_LAYER: int = 40
    TPU_MK_CUT_MOEITEM_ARMS: str = "cap,p144,p196"
    TPU_MK_CUT_MOEITEM_INNER: str = "2,10,64"
    # At the cut op's first call after the adapter's warm-up (a served step),
    # every rank calls the op's module again on that call's operands, the
    # operands the call wrote in place put back before each call: for each
    # count of TPU_MK_CUT_OPLOOP_CALLS that many calls, waited on every
    # TPU_MK_CUT_OPLOOP_HOLD calls, then a profile of
    # TPU_MK_CUT_OPLOOP_PROFILE_CALLS calls (every rank traces; the captures
    # of TPU_MK_CUT_OPLOOP_PROFILE_RANKS go to
    # CDK_OUTPUT_DIR/mk-oploop-xprof/). MkEngine.oploop_rearm arms one more
    # phase of TPU_MK_CUT_OPLOOP_REARM_CALLS at the next call. A line a rank
    # and phase (MK_OPLOOP) and CDK_OUTPUT_DIR/mk-oploop-r<rank>.json.
    TPU_MK_CUT_OPLOOP: bool = False
    TPU_MK_CUT_OPLOOP_CALLS: str = "300,4000"
    TPU_MK_CUT_OPLOOP_REARM_CALLS: int = 300
    TPU_MK_CUT_OPLOOP_PROFILE_CALLS: int = 5
    TPU_MK_CUT_OPLOOP_PROFILE_RANKS: str = "0,8"
    # Calls TPU_MK_CUT_OPLOOP holds before waiting on the last of them.
    TPU_MK_CUT_OPLOOP_HOLD: int = 300
    # Rank 0 writes each megakernel step's union counts (live tiles and
    # requests of every MLA lane call's records block, summed over the
    # ranks) with the op's call count to CDK_OUTPUT_DIR/mk-flags-b<rows>.jsonl.
    TPU_MK_CUT_FLAGS_LOG: bool = False
    # The cut op's read-back also on the first admitted step with each of
    # these live request counts (a partial step: fewer requests than fill the
    # bucket), beside TPU_MK_CUT_READBACK's first steps. An entry "<n" takes
    # the first admitted step with fewer than n live requests, so a count the
    # live set steps over is not missed.
    TPU_MK_CUT_READBACK_AT: list[str] = []
    # The cut step's index shares take an admitted step's requests in the
    # share-balanced order (mk_tables.share_order: by index scan tiles, most
    # first, each into the share with the fewest tiles that has a slot), the
    # step's tokens, positions and attention metadata laid in that order
    # inside the step program and its output rows put back in batch order.
    # It changes the step program's graph only, which keeps its compile-cache
    # folder by name (MkEngine._build), so it stays out of the compile key.
    TPU_MK_CUT_SHARE_ORDER: bool = False
    # A test leg whose buckets deal their requests over the index shares by
    # different rules (the keys' share_rule): bound only with this set. A leg
    # of record has one deal law, and its bind refuses buckets that differ.
    TPU_MK_CUT_SHARE_RULES_MIXED: bool = False
    # Served steps between the page 0 probe's readings (runner/page0_probe.py:
    # page 0's non-zero words of the megakernel pools at load, warm-up and
    # served steps, logged by each rank); 0 or unset: off.
    TPU_MK_PAGE0_PROBE: int = 0
    # Folder rank 0 dumps its XLA modules into ("": none), the modules whose
    # names TPU_MK_CUT_XLA_DUMP_RE matches; read before the first compile.
    TPU_MK_CUT_XLA_DUMP: str = ""
    # At bind: every weight and expert operand read back to the host and
    # digested there, the weights against their digests before the upload
    # (MK_DIGESTS; host code, no device program).
    TPU_MK_CUT_DIGESTS: bool = True
    # JSON of reference digests ({rank: {operand: [whole, by ordinal...]}}),
    # the driver's weights dump laid by the same function, compared at bind.
    TPU_MK_CUT_DIGESTS_REF: str = ""
    # The export key each bucket binds ("<rows>:<key>,..."; "" any): a bind
    # computing another key, or finding it unstored, is refused, never lowered.
    TPU_MK_CUT_EXPECT_KEY: str = ""
    # Export keys ("<key>,...") whose builder records no decode prologue form,
    # bound as the XLA path's form whatever the engine's env selects; any
    # other key without the record is refused (mk_program.check_form).
    TPU_MK_CUT_FORM_OLD: str = ""
    TPU_MK_CUT_XLA_DUMP_RE: str = ".*"


def _live_counts(env_name: str) -> list[str]:
    """The distinct comma-separated entries of `env_name`, each a live request
    count n (1 or more) or "<n" (n 2 or more: the first count below n), the
    counts first; raises on any other entry."""
    out = set()
    for v in os.getenv(env_name, "").split(","):
        v = v.strip()
        if not v:
            continue
        below = v.startswith("<")
        n = int(v[1:] if below else v)
        if n < (2 if below else 1):
            raise ValueError(f"{env_name}: {v!r} names no live request count")
        out.add(f"<{n}" if below else str(n))
    return sorted(out, key=lambda e: (e.startswith("<"), int(e.lstrip("<"))))


environment_variables: dict[str, Any] = {
    # Log per-rank allocator statistics and the device tensor account at
    # model load, KV allocation and engine ready (worker/hbm_account.py).
    "TPU_HBM_ACCOUNT": env_bool("TPU_HBM_ACCOUNT"),
    # Ranks that also log the parameter table and unowned device tensors.
    "TPU_HBM_ACCOUNT_DETAIL_RANKS": lambda: os.getenv(
        "TPU_HBM_ACCOUNT_DETAIL_RANKS", "0,8"
    ),
    # Evict every executable in the rank's compilation cache once the weights
    # are loaded. libtpu keeps each loaded program and sizes the one temp
    # region all programs share to the largest temp among them, so the load's
    # own programs otherwise hold that region for the life of the engine. A
    # later call that needs an evicted program compiles it again.
    "TPU_EVICT_PROGRAMS_AFTER_LOAD": env_bool("TPU_EVICT_PROGRAMS_AFTER_LOAD"),
    # Decode-step capture for standalone replays (runner/mk_capture.py): at load,
    # the backbone's layers get capture buffers that the traced step writes
    # (layer inputs, attention and MLP inputs, router logits, indexer top-k), and
    # a bench can then ask for one step's buffers, inputs, runtime tables, KV
    # pages and sampler and draft calls over collective_rpc. Off: nothing is
    # installed and the traced program is unchanged.
    "TPU_MK_CAPTURE": env_bool("TPU_MK_CAPTURE", default=False),
    # Where a capture file goes when its gs:// upload fails; the cdk job's output
    # dir by default, which the job's outputs carry.
    "TPU_MK_CAPTURE_FALLBACK_DIR": lambda: os.getenv(
        "TPU_MK_CAPTURE_FALLBACK_DIR", os.getenv("CDK_OUTPUT_DIR")
    ),
    # The rows each capture tap buffer holds; 0: the runner's max_num_tokens. A
    # forward with more rows than this writes no taps (a decode capture's taps
    # take a bucket's rows, and the buffers sit in HBM beside the engine).
    "TPU_MK_CAPTURE_ROWS": env_int("TPU_MK_CAPTURE_ROWS", 0),
    # The decoder layers whose modules get capture taps ('a-b,c,...'); empty:
    # every layer. Layers without taps trace to nothing, so every compiled
    # graph carries the same taps whatever its rows.
    "TPU_MK_CAPTURE_LAYERS": lambda: os.getenv("TPU_MK_CAPTURE_LAYERS", ""),
    # The cut op's read-back keeps every layer's raw written rows (the
    # megakernel's, stock's and the staged slabs') on every rank, in
    # mk-rows-rank<RR>-<n>.npz, so an event on any DCP member can be read by
    # element afterwards; off: rank 0's only.
    "TPU_MK_READBACK_ROWS_ALL": env_bool("TPU_MK_READBACK_ROWS_ALL", True),
    # The cut op's read-back puts every pool page the megakernel's step
    # changed back as it found it before the stock step runs, so both steps
    # write from one state, and reports, by pool and layer, the slots each
    # step changed (the index pools whole, the latent and rotary pools on the
    # step's own and probe pages). Host-side only: no compiled graph reads it.
    "TPU_MK_READBACK_PLACEMENT": env_bool("TPU_MK_READBACK_PLACEMENT", False),
    # With TPU_MK_READBACK_PLACEMENT, a byte (hex, e.g. "7e") that fills every
    # own slot of the read-back step in every pool before each arm's step:
    # a slot an arm writes is one whose sentinel is gone, and an own row read
    # before it is written reads the sentinel. "": no sentinel. Host-side
    # only: no compiled graph reads it.
    "TPU_MK_READBACK_SENTINEL": lambda: os.getenv("TPU_MK_READBACK_SENTINEL", ""),
    # The cut op digests every operand it only reads (experts, laid weights,
    # tables, plans, the run-time zero) at bind, and again in the adapter's
    # status after the steps it ran, and reports the operands whose digest
    # moved. Host-side only: no compiled graph reads it.
    "TPU_MK_RO_DIGEST": env_bool("TPU_MK_RO_DIGEST", False),
    # Stock's own modes over a replayed capture (runner/mk_bench.replay_run):
    # 'MODE:FORM:LAYERS+...', MODE eager|compiled, FORM chain|tf.
    "TPU_MK_CHAIN_RUNS": lambda: os.getenv("TPU_MK_CHAIN_RUNS", ""),
    # Rank 0 logs a record of every model step (runner/step_record.py: start,
    # requests, tokens, bucket, the megakernel adapter's decision, emitted
    # tokens), this many records a line; 0: off.
    "VLLM_TPU_STEP_RECORD": env_int("VLLM_TPU_STEP_RECORD", 0),
    # Log each rank's per-step host time by runner phase every N steps
    # (0 = off); runner/host_phases.py.
    "VLLM_TPU_HOST_PHASES": env_nonnegative_int("VLLM_TPU_HOST_PHASES", 0),
    # The cdk job pod's output folder, set by the job launcher for each pod;
    # files written there travel with the job's outputs. Unset outside a job.
    "CDK_OUTPUT_DIR": lambda: os.getenv("CDK_OUTPUT_DIR"),
    # Decode megakernel adapter (runner/mk_engine.py): build one step program per
    # row bucket at load and run it on the verify steps it admits; every other
    # step runs the stock backbone and is counted under its decline reason.
    "TPU_MK_ENGINE": env_bool("TPU_MK_ENGINE", default=False),
    # Row buckets, comma-separated; each is a multiple of the 4 rows a request.
    "TPU_MK_ENGINE_ROWS": env_str("TPU_MK_ENGINE_ROWS", "128"),
    # The longest sequence (cached tokens plus the step's rows) a step may hold.
    "TPU_MK_ENGINE_CTX_CAP": env_int("TPU_MK_ENGINE_CTX_CAP", 131072),
    # The op inside each bucket's program: "standin" runs the stock decoder layers,
    # "program" the composed decode program (runner/mk_program.py).
    "TPU_MK_ENGINE_OP": env_str("TPU_MK_ENGINE_OP", "standin"),
    # The "program" op: the serving-roofline tree it builds from, the build's
    # config (a JSON file, bottomup.compose.mk_serve.serve_config's; for the
    # "cut" op at several buckets a path with "{rows}" in it, one config a
    # bucket), and the folder of the DCP groups' o_proj files
    # (g<g>.safetensors, gs:// or local).
    "TPU_MK_PROGRAM_ROOT": env_str("TPU_MK_PROGRAM_ROOT", ""),
    "TPU_MK_PROGRAM_CONFIG": env_str("TPU_MK_PROGRAM_CONFIG", ""),
    "TPU_MK_PROGRAM_OPROJ": env_str("TPU_MK_PROGRAM_OPROJ", ""),
    "TPU_MK_CUT_WRITER": env_str("TPU_MK_CUT_WRITER", "program"),
    "TPU_MK_CUT_EXPORT": env_str("TPU_MK_CUT_EXPORT", ""),
    "TPU_MK_CUT_SPLIT": env_bool("TPU_MK_CUT_SPLIT", default=True),
    "TPU_MK_CUT_REBIND": env_bool("TPU_MK_CUT_REBIND", default=False),
    "TPU_MK_CUT_READBACK": env_int("TPU_MK_CUT_READBACK", 0),
    "TPU_MK_CUT_OWN_FLAGS": env_bool("TPU_MK_CUT_OWN_FLAGS", default=True),
    "TPU_MK_CUT_TABLE_CHECK": env_bool("TPU_MK_CUT_TABLE_CHECK", default=True),
    "TPU_MK_CUT_ROTARY_PACK": env_bool("TPU_MK_CUT_ROTARY_PACK", default=True),
    "TPU_MK_CUT_ROTARY_BF16": env_bool("TPU_MK_CUT_ROTARY_BF16", default=False),
    "TPU_MK_ENGINE_CHECK": env_bool("TPU_MK_ENGINE_CHECK", default=True),
    "TPU_MK_SCALE_PLANT": env_str("TPU_MK_SCALE_PLANT", ""),
    "TPU_MK_PLANT": env_str("TPU_MK_PLANT", ""),
    "TPU_MK_QUAR_BOUND": env_bool("TPU_MK_QUAR_BOUND", default=True),
    "TPU_MK_CUT_FAST_CALL": env_bool("TPU_MK_CUT_FAST_CALL", default=True),
    "TPU_MK_CUT_FLAGS_AT_RELEASE": env_bool(
        "TPU_MK_CUT_FLAGS_AT_RELEASE", default=True
    ),
    "TPU_MK_QUAR_STAGE2": env_bool("TPU_MK_QUAR_STAGE2", default=False),
    "TPU_MK_CUT_HOLD_AFTER": env_bool("TPU_MK_CUT_HOLD_AFTER", default=False),
    "TPU_MK_CUT_LAUNCH_LOG": env_int("TPU_MK_CUT_LAUNCH_LOG", 0),
    "TPU_MK_CUT_COMPILE_SLOTS": env_int("TPU_MK_CUT_COMPILE_SLOTS", 0),
    "TPU_MK_CUT_ADDR_LOG": env_bool("TPU_MK_CUT_ADDR_LOG", default=False),
    "TPU_MK_CUT_METER": env_bool("TPU_MK_CUT_METER", default=False),
    "TPU_MK_CUT_METER_LAYER": env_int("TPU_MK_CUT_METER_LAYER", 40),
    "TPU_MK_CUT_MOEITEM": env_str("TPU_MK_CUT_MOEITEM", ""),
    "TPU_MK_CUT_MOEITEM_ROUTE": env_str("TPU_MK_CUT_MOEITEM_ROUTE", ""),
    "TPU_MK_CUT_MOEITEM_LAYER": env_int("TPU_MK_CUT_MOEITEM_LAYER", 40),
    "TPU_MK_CUT_MOEITEM_ARMS": env_str("TPU_MK_CUT_MOEITEM_ARMS", "cap,p144,p196"),
    "TPU_MK_CUT_MOEITEM_INNER": env_str("TPU_MK_CUT_MOEITEM_INNER", "2,10,64"),
    "TPU_MK_CUT_OPLOOP": env_bool("TPU_MK_CUT_OPLOOP", default=False),
    "TPU_MK_CUT_OPLOOP_CALLS": env_str("TPU_MK_CUT_OPLOOP_CALLS", "300,4000"),
    "TPU_MK_CUT_OPLOOP_REARM_CALLS": env_int("TPU_MK_CUT_OPLOOP_REARM_CALLS", 300),
    "TPU_MK_CUT_OPLOOP_PROFILE_CALLS": env_int("TPU_MK_CUT_OPLOOP_PROFILE_CALLS", 5),
    "TPU_MK_CUT_OPLOOP_PROFILE_RANKS": env_str(
        "TPU_MK_CUT_OPLOOP_PROFILE_RANKS", "0,8"
    ),
    "TPU_MK_CUT_OPLOOP_HOLD": env_int("TPU_MK_CUT_OPLOOP_HOLD", 300),
    "TPU_MK_CUT_FLAGS_LOG": env_bool("TPU_MK_CUT_FLAGS_LOG", default=False),
    "TPU_MK_CUT_FRESH_LAYERS": lambda: sorted(
        {
            int(v)
            for v in os.getenv("TPU_MK_CUT_FRESH_LAYERS", "").split(",")
            if v.strip()
        }
    ),
    "TPU_MK_CUT_READBACK_AT": lambda: _live_counts("TPU_MK_CUT_READBACK_AT"),
    "TPU_MK_CUT_SHARE_ORDER": env_bool("TPU_MK_CUT_SHARE_ORDER", default=False),
    "TPU_MK_CUT_SHARE_RULES_MIXED": env_bool(
        "TPU_MK_CUT_SHARE_RULES_MIXED", default=False
    ),
    "TPU_MK_PAGE0_PROBE": env_int("TPU_MK_PAGE0_PROBE", 0),
    "TPU_MK_CUT_XLA_DUMP": env_str("TPU_MK_CUT_XLA_DUMP", ""),
    "TPU_MK_CUT_DIGESTS": env_bool("TPU_MK_CUT_DIGESTS", default=True),
    "TPU_MK_CUT_DIGESTS_REF": env_str("TPU_MK_CUT_DIGESTS_REF", ""),
    "TPU_MK_CUT_EXPECT_KEY": env_str("TPU_MK_CUT_EXPECT_KEY", ""),
    "TPU_MK_CUT_FORM_OLD": env_str("TPU_MK_CUT_FORM_OLD", ""),
    "TPU_MK_CUT_XLA_DUMP_RE": env_str("TPU_MK_CUT_XLA_DUMP_RE", ".*"),
    # Built and warmed, but admitting no step until switched on at runtime.
    "TPU_MK_ENGINE_OFF": env_bool("TPU_MK_ENGINE_OFF", default=False),
    # Rank 0 logs the decision counts every this many decisions (0: never).
    "TPU_MK_ENGINE_LOG_EVERY": env_int("TPU_MK_ENGINE_LOG_EVERY", 2000),
    "TPU_MK_ENGINE_BUCKETS": env_str("TPU_MK_ENGINE_BUCKETS", ""),
    "TPU_MK_ENGINE_OP_MS": env_str("TPU_MK_ENGINE_OP_MS", ""),
    "TPU_MK_ENGINE_STOCK_MS": env_str("TPU_MK_ENGINE_STOCK_MS", ""),
}


@functools.cache
def _cached(name: str) -> Any:
    return environment_variables[name]()


def __getattr__(name: str) -> Any:
    """A switch declared here, read like envs.py reads its own (cached once
    `envs.enable_envs_cache()` has run); any other name from envs.py."""
    if name in environment_variables:
        if hasattr(_envs.__getattr__, "cache_info"):
            return _cached(name)
        return environment_variables[name]()
    return getattr(_envs, name)


def __dir__() -> list[str]:
    return list(environment_variables.keys())


def armed() -> bool:
    """Whether this start runs megakernel code inside the engine: the adapter
    (TPU_MK_ENGINE) or the decode-step capture (TPU_MK_CAPTURE)."""
    return bool(environment_variables["TPU_MK_ENGINE"]()) or bool(
        environment_variables["TPU_MK_CAPTURE"]()
    )


def builder_words(prefixes: tuple[str, ...]) -> dict[str, str]:
    """Every environment word under `prefixes` that is set: the program
    builder's own words (serving-roofline bottomup and parasim), which the
    compose cache names its entries by (runner/mk_compose.py)."""
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith(prefixes)}


def word_values(names: list[str]) -> dict[str, str | None]:
    """The values of environment words (None where unset): those a compose
    read, which the compose cache compares before it takes an entry
    (runner/mk_compose.py)."""
    return {n: os.environ.get(n) for n in names}
