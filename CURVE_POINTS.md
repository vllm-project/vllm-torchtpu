# CURVE_POINTS: `shriharim/q38-1p1d-curve` (sheet `q38-1p1d-curve-1125`)

This branch is the one tree for the team hand-off of this curve. Every posted point of the sheet re-runs from it, each through a
form key (`Q38_FORM`). Points that need no form key on their own tree get one here. The table says, per point, which code the
point ran, which form key re-runs it here, and whether that form's code is byte-identical (by git tree id) or covered by a proof.

## What the branch is

- **Push 8b (on push 8a): three test-scaffold fixes, and the sheet moves since push 8a.** Tests only: `src/` is unchanged
  (SRC `969b8dc2af`), so no form and no posted point's code changes. The numbers below are those of push 7's defects list.
  - (1) fixed: `tests/conftest.py` guards the `_reset_ep_device_placement` reset with
    `hasattr(ep_mesh, "_GATHERED_DEVICE_IDS")` (one line). At top level the name exists and both resets run as before.
  - (2) fixed: the new `tests/models/qwen4_exp_test_utils.py` re-exports `q4exp_text_config` from
    `tests/models/vllm/qwen4_exp_test_utils.py`, so the 14 import lines in 11 modules resolve, at top level too. Its import
    line is J10 v4-v5's shim; only the comment differs.
  - (3) fixed for the two P/D modules that need only `_make_vllm_config`: the new
    `tests/distributed/q38_connector_test_config.py` holds a byte copy of that function (stdlib imports only), and
    `test_qwen4_exp_pd_draft_kv.py` / `test_qwen4_exp_decode_prefix_cache.py` import it from there, so P-E3's G2 row runs
    under a form. `test_qwen4_exp_pd_connector.py` still imports `test_tpu_connector.py` and stays form-bound.
  - (4) standing, by choice: the qwen4_exp test modules keep importing `vllm_torchtpu.models.qwen4_exp`, which no form
    carries; the forms go away when the branch folds into main. Form runs of those modules map 3 dotted prefixes in a proof
    copy (`models.qwen4_exp.exp.kernels` -> `kernels.qwen4_exp`, `models.qwen4_exp.exp.layers` -> `layers`,
    `models.qwen4_exp` -> `models.vllm.qwen4_exp`), as J10 v6 does.
  - Sheet moves since push 8a: hix c32s4-r2 (`j-85a59853`) was posted to this sheet on 2026-12-02 19:01Z (nothing
    untagged). It uses the same gate pair as c28s4.
  - Proof: J10 v6 `q38-cpu-cb24-j10v6-b1eh` j-c8cf3a6a-9e08-4a78-ae89 J10 SUMMARY PASS rows=114/114 flagoff=48/48 base=118/118 mutants=94/94 l3b=12/12 s4d=8/8 gate=ok regfail=0.
    It ran on this push's code head. Each of (1)-(3) is shown by a control pair (the error on the push-8a test tree, gone on
    this head), and the 6 G2 checks gate again.
- **Push 8a (docs only, on push 7): hix c28s4 posted, hix c32s4-r2 listed.** hix c28s4 (`j-4f7cc33d`, 57.69 @ 450.80, TTFT p90
  8.068 s, D2 0.0736) was posted to this sheet on 2026-12-02 18:44Z and untagged the FP4 B6 point `j-2cac7223` (56.71 @ 425.82),
  which it strictly dominates; both re-run from this branch (`Q38_FORM=hixs` / `Q38_FORM=q38fx`). hix c32s4-r2 (`j-85a59853`,
  59.48 @ 449.59, TTFT p90 9.503 s, D2 0.0802) is listed under 'Points in flight' and posts after `curve_postcheck.py` passes on
  this pushed head. Exact-form cold 2-sigma gate pair `q38_jxv3gx28hx` (GSM8K + LongBench-v2, real AL, thinking ON, on GSC since Exos refuses EVAL): PASS on both legs (gsm 2026-12-01, lb r2 2026-12-02; LEAD 2026-12-02T18:30:46Z); c32s4-r2's server env is byte-identical to c28s4's (only client concurrency and salt differ), so the pair covers both. No code changes.
- **Push 7 (on push 6): fix E for the posted b1 points, FIX-H, and the startup delta.** Every frozen form below is new; no
  existing frozen form changes, so every posted point keeps re-running on the form its row names.
  - Frozen forms `b1h0eh` / `b1feh` = `b1h0` / `b1f` + fix E's b1 half (the 12 `_forms/b1` files of P-E3 `42d5fd04c0`, with the
    P-E3f fast-path gate; flag `QWEN4_EXP_PD_DRAFT_CACHE`, default off) + FIX-H (4 of those files). `b1h0eh` (git tree
    `32c1ec8507`) is the b1fx DEV tree `85216f7797`'s `_forms/b1` byte for byte; `b1feh` (`93047580da`) carries b1f's own
    `tpu_connector.py`, `pd_connector.py` and `pd_staging.py`, each three-way merged with the E hunks.
  - Frozen forms `b3feh` / `q38fxeh` = `b3fe` / `q38fxe` + FIX-H (4 / 3 files): FIX-H's in-place edits of `b3fe` / `q38fxe`,
    carried as new names (git trees `f6c4183827` / `c8f484e786`, the trees FIX-H's CPU proof ran on).
  - FIX-H on the living `b1` / `b3` / `q38f` + its CPU test `tests/core/test_q38_fixh_load_failure.py`. `b1` / `q38f` equal
    FIX-H's trees byte for byte; in `b3` (which carries pushes 4-5) `producer_draft_cache.py` and `raiden_connector.py` are
    three-way merges whose two deltas commute.
  - FIX-H is NOT behind a flag: on a multi-group model a failed host-tier load is reported per request (request-level
    failed_recving) instead of raising vLLM's block-level invalid_block_ids error that ended the engine; with fix E on, a
    draft window that loses its pins drops alone. `kv_load_failure_policy` stays 'fail'. Forms without FIX-H keep the old
    behaviour.
  - Disclosed: in `b1h0eh` / `b1feh` (as in the living `b1` since push 3) `divergent_hybrid_hits.py`, `eagle_block_drop.py`
    and `mamba_checkpoint_retention.py` log through `vllm_torchtpu.logger` (logger name prefixed 'vllm.', so their lines go
    through vLLM's handler) instead of `vllm.logger` as in `b1h0` / `b1f`; the message texts are unchanged and no reader of
    ours keys on those logger names (checked 2026-12-02). CDEFER (push 4) has no pytest file: its 3 files are unchanged by
    push 7 and the merged `b3` files carry exactly FIX-H's changed lines; its served behaviour is of record from pushes 4-5.
    The patch-registry manifest test (`test_manifest_preserves_lifecycle_dependencies`) reads the top-level
    `src/vllm_torchtpu/patch_registry.py` by path, so it cannot measure a form's own registry; J10 runs it as a descriptive
    row only.
  - Known test-scaffold defects (all four pre-date push 7, which changes none of these files):
    (1) since push 6, the base's `tests/conftest.py` autouse fixture `_reset_ep_device_placement` clears
    `ep_mesh._GATHERED_DEVICE_IDS`, which only the top-level `ep_mesh.py` defines; no form's `ep_mesh.py` has it, so under
    `Q38_FORM` every test that takes the fixture errors on setup or teardown. (2) since `943ab349e0`, 14 import lines in 11
    test modules read `tests.models.qwen4_exp_test_utils`, but the helper is `tests/models/vllm/qwen4_exp_test_utils.py`, so
    they fail with ModuleNotFoundError. (3) `tests/distributed/test_tpu_connector.py` imports upstream #3686's telemetry names
    (`DEFAULT_LABEL_VALUE` ...), which only the top-level `telemetry_utils.py` defines and no form copy has, so P-E3's G2 row
    (the connector admits the producer and the staged decode only) fails under any `Q38_FORM`. (4) since `943ab349e0`, the
    qwen4_exp test modules import `vllm_torchtpu.models.qwen4_exp`, the top-level native stack, which no form carries (the
    forms carry `models/vllm/qwen4_exp`), so under any `Q38_FORM` they fail with ModuleNotFoundError. J10 v5 ran with (1)
    guarded by one `hasattr` check, (2) bridged by a one-line re-export of `q4exp_text_config` and (4) avoided by using the
    `981a94f222` versions of the 11 test modules of its import closure that read that path (they differ from the branch's
    only in their import statements), all in its working copies only, each after a control run without it showed the error;
    the 6 G2 checks were reported descriptively (the (4) overlay does not clear (3)), so G2 is not proven at this head. The
    earlier runs failed on exactly these: J10 v2 `j-51d02dc2` on (1), J10 v3 `j-fe6a68be` on (2) and (3), J10 v4 `j-e974ba23`
    on (4). Push 8b fixes (1)-(3); see its bullet.
  - STARTUP-4 delta v2 (Silky's revised helper compile cache #3425 and artifact store #3207) in the living `b1` / `b3` /
    `hix` / `q38f` (4 files each) + 5 test files, cherry-picked as its two commits (C1 code, C2 tests), because its base `981a94f222` is not in this line; the three stack commits are re-parented here with trees equal to the PD commits' except this file.
  - Proofs: J10 v5 `q38-cpu-cb22-j10v5-b1eh` j-1ed95493-3c81-48a7-9959 J10 SUMMARY PASS rows=112/112 flagoff=48/48 base=116/116 mutants=92/92 l3b=12/12 s4d=8/8 gate=ok regfail=0; FIX-H `q38-cpu-dkve7-fixh` j-94213374 (FIXH SUMMARY PASS rows=60/60 base=5/5 mutants=12/12);
    startup `q38-cpu-s4d-dev0v2` j-a2a03f7d-b971-48fb-9bf0 (S4D DEV0 SUMMARY PASS, legs 8 pass 8, mutants 21/21).
- **Re-base on Jiaxin's `caojx/qwen38-flash-1130` at `aa13fba072` (push 6; merge commits PD `e9bcf04da1`, 1P1D `91fbfe6133`):** a merge with his
  tip as first parent and our previous head as second parent (nothing rebased, so every proven commit stays an ancestor). Tree rule
  (`m1130_pipe_v3.py`): his tree everywhere, except that these stay exactly ours: `src/vllm_torchtpu/_forms` (all forms; every form tree id
  is unchanged by the merge), the gate `src/vllm_torchtpu/__init__.py`, `src/sitecustomize.py`, `examples/disagg/toy_proxy_server.py` and
  `_q38_proxy_forms`, this file, `tests_oxpd`, `q38_*` and `tests/q38_*`. His main package differs from his tip only in the two H8
  collectives files of P-AR384 (`models/qwen4_exp/exp/kernels/collectives/tp8_ar_decode_fn.py`, merged hunk by hunk, and
  `tp8_hier_all_reduce.py`), default off as before. Our 15 added test files are kept; 4 `tests/q38_*` files take his module moves in
  their imports; the two form-run tests `tests/core/test_q38_pe3f_b1.py` and `test_q38_pe3t_b1.py` stay byte for byte ours (they run
  under `Q38_FORM=b1`, whose package keeps the old `models/vllm/qwen4_exp` layout). The bullets below describe our line before this
  merge; the merge changes none of their form code. Proof: J9b under "Proofs of record".
- **Base: Jiaxin's `caojx/qwen38-flash-1125-2` at `54e26bac92`** (parent 1 of every merge). His curveox-cloud and pd-ratio-proposal
  points ran tarballs named `vllm-torchtpu-1125-2` / `vllm-torchtpu-efd-54e26bac92` (CURVE-AUDIT-1 1.1; the exact commit is inferred
  from the names). His `_forms/oxpd` is unchanged here (tree `1e7bd4c339`), so his `Q38_OXPD_FORM=1` points run his code as on his
  branch. His main package differs from his branch in three files: `__init__.py` (five more names in the `Q38_FORM` list and its
  docstring; nothing changes when `Q38_FORM` is unset) and the two H8 collectives files of our P-AR384 commit `28240ea000`
  (`kernels/collectives/tp8_ar_decode_fn.py` and `tp8_hier_all_reduce.py`, merged in with `b7261403bd`). P-AR384 is default off:
  with `VLLM_TPU_DECODE_TP_AR_MAX_ROWS` unset the H8 row cap stays 256. Because `kernels/` is in the runtime compile-cache key, a
  main-package run of this tree compiles cold once. Jiaxin's 26 changed test files give equal per-test outcomes here and on
  `54e26bac92` (proof P3 below).
- **On top, merged (not rebased, so the proven commits stay ancestors):** our `shriharim/qwen38-flash-1125` line up to PAIRKV
  `0d17984384` (forms `q38f` with FP4MK + PAIRKV, `hix`, the b3 / C2 era forms), then `shriharim/q38-h8merge-b1-1127` `b7261403bd`
  (the living `b1` / `b3` / `d1121` with every lever merged there: FP4D, P-AR384, PLEFAST, PRIME-EARLY, LAND-PREP, FAST_COMPILED_CALL,
  H0a, MOED XCHG / MFC h8, QSA step plan; each env-keyed and default off).
- **Frozen forms added for old points:** `w3` (the `2bc75911f5` package our older oxpd points ran, because `_forms/oxpd` is now Jiaxin's);
  `b1f` / `b3f` (the `99b8276fa8` `b1` / `b3` packages the C2 and b3-PD points ran, because `b1` / `b3` are now `b7261403bd`'s);
  `q38fpk` (`5626375c76`'s `q38f`, tree `6057773e72`: the decode package of the PAIRKV cars, because this branch's living `q38f`
  carries the 9 FP4MK files on top of it); `q38fx` (the Exos tree's `q38f`, tree `8db034be2e` = `3b578d14ad` + the 7 files of the
  Exos `q38fpp1` pre-patch: the Exos FP4 points ran it). Added by the commit `937074d386` (M5).
- **Frozen copies of the living forms (freeze commit):** `b1h0` / `b3fa` / `q38fh1` / `hixf` = M5's living `b1` / `b3` / `q38f` /
  `hix` byte for byte (trees `37473cc677` / `fb68add9e6` / `29fe8963e3` / `513dfe3702`). They were frozen before any q38 lever edits
  the living forms, so the points that ran those living dirs (h0, FP4-A, C1, C2, the H1 decode leg, and the T37w, C3 and s24
  cars) keep re-running exactly.
- **Frozen union form `q38fxp` (added on top of the stack, no point yet):** `q38fx` + the 3 PAIRKV files of M5's `q38f`
  (`pd_paired.py` added, `pd_staging.py`, `pool_layout.py`), git tree `e7c513f720`. Built the other way, `q38fh1` (M5's `q38f`)
  + `q38fx`'s 7 Exos files, it is the same tree: the 10 paths where `q38fx` and `q38fh1` differ split into 7 Exos files and 3
  PAIRKV files with no overlap. It is the Exos-patched `q38f` with paired draft KV, for the DEV-Z2 draft-KV fix on Exos
  (`QWEN4_EXP_PACK_MAIN_KV=1`; `q38fx`'s `pd_staging.py` refuses that key, the union's does not). Serve it with
  `Q38_FORM=q38fxp`: the Exos bootstrap patches only the main package's 7 files. `QWEN4_EXP_PACK_MAIN_KV` is not in the
  compile-cache key, so arms that differ in it need separate cold caches. No new code.
- **Fix E (push 2; PD `143c491595`, 1P1D `7b0ed3a7be`):** the producer draft-KV cache and the b3 decode-side `draft_cached`
  port, key `QWEN4_EXP_PD_DRAFT_CACHE` (default off). It edits only the living `b3` (12 files) and the living `q38f` (4 files:
  the decode-side consumer of the producer's published draft end), plus 3 test files. Posted points run frozen forms, so no
  posted point's code changes.
- **Landing chain on top of fix E (push 3).** Each lever is env-keyed and default off; each frozen form is new, and no existing
  frozen form changes. In order:
  - MKGLUE-1 P1a in the living `q38f` (the layer-47 fold composes with GDN-REL-FETCH, L1-SELLOOP and L1-QX; the gate stays
    `VLLM_TPU_MK_L47_FOLD`), then its tests.
  - Fix E on the living `b1` (P-E3), same key.
  - FDAS in the living `b3` (`VLLM_TPU_FUSED_DRAFT_ALL_STEPS`, a port of Shubham Agarwal's za16 key).
  - TIER-X2 under fix E in the living `b3` (`Q38X2_NODES_BY_DECODE`: one store node per shard over a multi-decode job).
  - Fix E's producer half on the living `q38f` (P-E2), same key.
  - Frozen union form `q38fxe` (git tree `c8e4a6128a`) = `q38fxp` + the 8 `q38f` files of fix E and P-E2. It runs fix E on
    the Exos X path (the Exos bootstrap patches only the main package).
  - Frozen union form `b3fe` (git tree `e882ccaf73`, P-E4's proved form byte for byte) = `b3f` + P-E1's 11 fix E producer
    files. **It is a prefill / producer-leg form only** (the b3f-prefill + h0-decode car), not a b3 decode-leg form. It
    differs from the living `b3`'s fix E at 4 paths: at `producer_draft_cache.py`, `pd_connector.py` and `pd_staging.py` it
    carries P-E1, not the later P-E1b versions, and its `tpu_connector.py` is `b3f`'s (P-E1b's decode-side edit is not in it).
  - Frozen form `hixs` (form tree `aab7812c37`, package tree `db25de637b`) = `hixf` with the 7 files of the Exos pre-patch
    applied in the form copy: the package the hix c28s4 point served on Exos under `Q38_FORM=hix` from the pre-patched tree.
    That point re-runs with `Q38_FORM=hixs` on both legs.
- **CDEFER on top of the landing chain (push 4; PD `03cec0f1e1`, 1P1D `5d3bb1987b`):** `VLLM_TPU_PD_CONSUMER_DEFER` (default
  off) in the living `b3` only (`runner/tpu_runner.py`, `envs.py`, `compilation/tpu_compiler.py`; DSTEP's `d2e4a0ee78` re-parented
  onto the push-3 docs commit, no merge). On a pure KV consumer whose Raiden PD connector has no save path, `sample_tokens` waits for
  the previous step's sampled tokens after the draft launch instead of before it. A producer, `kv_both` or a connector with a save
  path keeps the early wait. The key changes host order only and is in the compile-cache ignore list, so setting it changes no
  compile key; unset, the gate is the stock one. Posted points run frozen forms, so no posted point's code changes.
- **L3-b on top of CDEFER (push 5; PD `573d961684`, 1P1D `b6e3b9dc7d`; three commits: the code, then two test-only commits):**
  `VLLM_TPU_OFFLOAD_PROMPT_TAIL_UNIT` (unset = off; 128 or 640) in the living `b3` only: compact prompt-end tail records in the host
  tier (new `offload/prompt_tail.py`; hooks in `raiden_connector.py`, `supersede.py`, `lookup_log.py`, `patch_registry.py` and fix E's
  `core/producer_draft_cache.py`), plus its CPU test file. With the key set it refuses to start (ValueError) unless the tier fits:
  among other conditions, no TIER-X2 shards may hold the tier classes. Re-parented from CACHEHIT's `d94774a11b` / `435d026cfb` /
  `b8a29cabfe` (built on push 2) with one file merge: in `raiden_connector.py` the merged file is exactly L3-b's file plus TIER-X2's
  6 telemetry lines (git merge-file clean). Posted points run frozen forms, so no posted point's code changes.
- Fact worth knowing: Jiaxin's `_forms/oxpd/vllm_torchtpu` (tree `e065b7fd65`) is byte-identical to our `q38f` package at `7af8e6ca0b`
  (shagarw's q38f-1124-opt). His PD-proposal decode form is the q38f code we serve, without our FP4MK / PAIRKV additions.

## How forms work

`src/vllm_torchtpu/__init__.py` reads `Q38_FORM` once at import. `Q38_FORM=<name>` points the package at
`src/vllm_torchtpu/_forms/<name>/vllm_torchtpu/` and nothing else from the main package runs. Unset runs the main package (Jiaxin's, with the two default-off P-AR384 files above);
`Q38_OXPD_FORM=1` runs `_forms/oxpd` (Jiaxin's). Frozen forms never change; living forms (`b1`, `b3`, `d1121`, `hix`, `q38f`) take new
levers env-keyed and default off.

## Posted points (8 jobs, membership as of 2026-12-08 20:15Z: B1 FP8 record `j-44cce0d1` re-posted, nothing untagged; at 2026-12-08 (done by 18:56:10Z): FP4 B1 `j-c275c999` and FP4 B5 `j-295c80c9` / `j-c3a81364` untagged for the all-FP8 sheets (USER direction, runs.md MAIN 18:47:39Z), nothing posted; at 2026-12-08 17:57:51Z: B2-HC dash point `j-6bf11561` posted on USER direction ahead of its exact-form gates, C2-f `j-0e5adfa9` / `j-23d6b74d` / `j-fb22a973` untagged (an earlier 17:40Z tag of the source job `j-69c8de71`, whose own published record has no throughput, was reverted at 17:48Z); at 2026-12-08 06:06Z: HIX800 c6s1l7h1 `j-adc077e5` posted (Exos), nothing untagged; at 2026-12-07 23:03Z: FP4-A B4 `j-b157161f` untagged (USER ruling 1.a), nothing posted; at 2026-12-05 21:51Z: HIX800 c7s1l7h1 `j-4a869a05` posted (Exos), nothing untagged; at 2026-12-05 21:49Z: HIX800 c21s3 `j-3a9ee439` posted (Exos), nothing untagged; at 2026-12-05 21:48Z: HIX800 c14s2 `j-d8f737a6` posted (Exos), nothing untagged; at 2026-12-04 08:07Z: B5 Z2SG z64 `j-295c80c9` and z48 `j-c3a81364` posted (GSC), nothing untagged; at 2026-12-02 19:01Z hix c32s4-r2 `j-85a59853` posted, nothing untagged; at 18:44Z hix c28s4 `j-4f7cc33d` posted and FP4 B6 `j-2cac7223` untagged; before that 2026-11-30 19:15Z)

| Job | Point (Mtok/$ @ x, TTFT p90 s) | Topology, c, seats | Ran (tree, selector) | Re-run here with | Code equality | Recipe / params of record |
|---|---|---|---|---|---|---|
| `j-44cce0d1-2f81-4116-9d19` | 317.50 @ 93.84 (TTFT 5.72) | 1P1D c212, d128 k2 / p14 (I: the T34a batch twin of c212-h0), FP8 decode (b0) | b7261403bd (pushed 2026-11-28 as shriharim/q38-h8merge-b1-1127), pre-forms car q38-dstk-b1c2-c212-b0 | U (its cmd has no Q38_FORM selector; the docs owner names the form on this branch that equals b7261403bd's b0 car) | U | stored render |
| `j-6bf11561-bf37-4ed2-95f5` | 294.02 @ 133.56 (TTFT 6.13) | CDKSC 1P1D c184, d64 k3 / p14, FP8 (`Qwen/Qwen3.8-Flash-Next-FP8`), 8 chips; B2-HC form = `Q38_FORM=b1` plus the HC decode keys `TPU_QWEN4_HC_DECODE_FOLD=1`, `TPU_QWEN4_HC_DECODE_FUSED=1`, `TPU_QWEN4_HC_DECODE_INJECT_FOLD=1`, `TPU_QWEN4_HC_DECODE_TILE_ROWS=512`, `TPU_QWEN4_HC_DECODE_W1_OVL=h`, `TPU_QWEN4_HC_DECODE_W1_SCHED=1`, `TPU_QWEN4_HC_DECODE_WIDE=1`. This job is a dash-point record (`mla-dash-point`) that carries the measured values of the serving job `j-69c8de71-f27f-4fbb-bef8` | `j-69c8de71`: map-dir `tree_b1c77stk3_hcovl1` on prefill and decode (git archive `12a56806e4` minus the b1 `envs.py` and `vllm_adapter.py`, plus 3 HCOVL farm copies; SRC `8864711a17`, TREE `fb0b936ac6c4a141`, per ROOF-DEC-93 2026-12-08T20:25:39Z), proxy map-dir `tree_17739744d`, `Q38_FORM=b1`, recipe `infx-qwen38-flash-agentx-disagg` | U (the three HCOVL files are not on this branch yet, so no form dir here equals the served tree) | U | stored render (CDKSC) |
| `j-4f7cc33d-d6c7-4658-b620` | 57.69 @ 450.80 (TTFT 8.07) | Exos 1P1D c28, d4 k3 / p8, hix form, FP8 decode (`VLLM_TPU_MK_L47_FOLD=1`, `VLLM_TPU_HXS_LEAN_DRAFT=1`) | Exos pre-patched tree `tree_494381f2c_pp` (`494381f2cf` + the Exos pre-patch of HIX-BUNDLE-5 `j-19bbebf6`; served SRC `6516b80aad`, TREE `511247c0b21e90ca`), `Q38_FORM=hix` | `Q38_FORM=hixs`, proxy `Q38_PROXY_FORM=exosimg` (the Exos image f1161cd65 proxy, blob `bc1e86d1b9`; on Exos the image file runs regardless of branch; J-PXIMG `j-31c71ed7`) | exact: `hixs` (form tree `aab7812c37`) == the served `_forms/hix`, file by file (J6 `j-2c187f4c-a276-4617-841d`) | stored render (Exos) |
| `j-85a59853-3589-4602-99ba` | 59.48 @ 449.59 (TTFT 9.50) | Exos 1P1D c32, d4 k3 / p8, hix form, FP8 decode (`VLLM_TPU_MK_L47_FOLD=1`, `VLLM_TPU_HXS_LEAN_DRAFT=1`); car `ea0a3f58`, as c28s4 except client concurrency 28 -> 32, salt and name | Exos pre-patched tree `tree_494381f2c_pp` (`494381f2cf` + the Exos pre-patch of HIX-BUNDLE-5 `j-19bbebf6`; served SRC `6516b80aad`, TREE `511247c0b21e90ca`), `Q38_FORM=hix` | `Q38_FORM=hixs`, proxy `Q38_PROXY_FORM=exosimg` (the Exos image f1161cd65 proxy, blob `bc1e86d1b9`; on Exos the image file runs regardless of branch; J-PXIMG `j-31c71ed7`) | exact: `hixs` (form tree `aab7812c37`) == the served `_forms/hix`, file by file (J6 `j-2c187f4c-a276-4617-841d`; c32s4-r2 ran the same map-dir tree, render-time TREE pin equal) | stored render (Exos) |
| `j-d8f737a6-ae2b-4ea2-82dd` | 32.54 @ 525.91 (TTFT 6.78) | Exos 1P1D c14, d2 k3 / p8, hix form, FP8 decode (`VLLM_TPU_MK_L47_FOLD=1`, `VLLM_TPU_HXS_LEAN_DRAFT=1`); HIX800 ladder note `5ffab5e8`, the posted hix s4 form except decode seats 4 -> 2, client concurrency 32 -> 14, salt and name | Exos pre-patched tree `tree_494381f2c_pp` (`494381f2cf` + the Exos pre-patch of HIX-BUNDLE-5 `j-19bbebf6`; served SRC `6516b80aad`, TREE `511247c0b21e90ca`), `Q38_FORM=hix` on both legs: the posted hix s4 form (`VLLM_TPU_MK_L47_FOLD=1`, `VLLM_TPU_HXS_LEAN_DRAFT=1`, FP8 decode) with only decode seats 4 -> 2, client concurrency 32 -> 14, salt and name changed (HIX800 ladder note `5ffab5e8`) | `Q38_FORM=hixs`, proxy `Q38_PROXY_FORM=exosimg` (the Exos image f1161cd65 proxy, blob `bc1e86d1b9`; on Exos the image file runs regardless of branch; J-PXIMG `j-31c71ed7`) | exact: `hixs` (form tree `aab7812c37`) == the served `_forms/hix`, file by file (J6 `j-2c187f4c-a276-4617-841d`); same map-dir tree as `j-85a59853` (render-time TREE pin equal) | stored render (Exos) |
| `j-3a9ee439-251e-4eee-825d` | 46.88 @ 485.84 (TTFT 4.95) | Exos 1P1D c21, d3 k3 / p8, hix form, FP8 decode (`VLLM_TPU_MK_L47_FOLD=1`, `VLLM_TPU_HXS_LEAN_DRAFT=1`); HIX800 ladder note `5ffab5e8`, the posted hix s4 form except decode seats 4 -> 3, client concurrency 32 -> 21, salt and name | Exos pre-patched tree `tree_494381f2c_pp` (`494381f2cf` + the Exos pre-patch of HIX-BUNDLE-5 `j-19bbebf6`; served SRC `6516b80aad`, TREE `511247c0b21e90ca`), `Q38_FORM=hix` on both legs: the posted hix s4 form (`VLLM_TPU_MK_L47_FOLD=1`, `VLLM_TPU_HXS_LEAN_DRAFT=1`, FP8 decode) with only decode seats 4 -> 3, client concurrency 32 -> 21, salt and name changed (HIX800 ladder note `5ffab5e8`) | `Q38_FORM=hixs`, proxy `Q38_PROXY_FORM=exosimg` (the Exos image f1161cd65 proxy, blob `bc1e86d1b9`; on Exos the image file runs regardless of branch; J-PXIMG `j-31c71ed7`) | exact: `hixs` (form tree `aab7812c37`) == the served `_forms/hix`, file by file (J6 `j-2c187f4c-a276-4617-841d`); same map-dir tree as `j-85a59853` (render-time TREE pin equal) | stored render (Exos) |
| `j-4a869a05-9f24-4821-beb5` | 14.69 @ 587.05 (TTFT 6.85) | Exos 1P1D c7, d1 k3 / p8, hix form, FP8 decode (`VLLM_TPU_MK_L47_FOLD=1`, `VLLM_TPU_HXS_LEAN_DRAFT=1`) + L7' (`TPU_TOKEN_BUCKET_EXTRA` 4:8, MK buckets 4:8:16) + H1 (`VLLM_TPU_MK_HIER=1`, `VLLM_TPU_HXS_AR0ST=0`); kita4 LEVEL 711, car `a96a3ffe` | Exos pre-patched tree `tree_494381f2c_pp` (the same map-dir as c7s1 `j-4075c083`; served SRC `6516b80aad`, TREE `511247c0b21e90ca`), `Q38_FORM=hix` on both legs: the c7s1 create command with exactly four env changes (M, diff of the two job descs): `TPU_TOKEN_BUCKET_EXTRA` 48:80:96:112:160:192:224 -> 4:8:48:80:96:112:160:192:224, `VLLM_TPU_MEGAKERNEL` buckets 8:16 -> 4:8:16, `VLLM_TPU_MK_HIER=1` added, `VLLM_TPU_HXS_AR0ST` 1 -> 0 (HIX800 kita4 note `fd4ad416`) | `Q38_FORM=hixs` with `TPU_TOKEN_BUCKET_EXTRA=4:8:48:80:96:112:160:192:224`, MK buckets `4:8:16` in `VLLM_TPU_MEGAKERNEL`, `VLLM_TPU_MK_HIER=1`, `VLLM_TPU_HXS_AR0ST=0`, proxy `Q38_PROXY_FORM=exosimg` (the Exos image f1161cd65 proxy, blob `bc1e86d1b9`; on Exos the image file runs regardless of branch; J-PXIMG `j-31c71ed7`) | exact: `hixs` (form tree `aab7812c37`) == the served `_forms/hix`, file by file (J6 `j-2c187f4c-a276-4617-841d`); same map-dir tree as `j-4075c083` / `j-85a59853` (same `--map-dir` and expected SRC hash in the create command) | stored render (Exos) |
| `j-adc077e5-41fe-49a8-8648` | 13.41 @ 597.22 (TTFT 7.23) | Exos 1P1D c6, d1 k3 / p8, hix form, FP8 decode (`VLLM_TPU_MK_L47_FOLD=1`, `VLLM_TPU_HXS_LEAN_DRAFT=1`) + L7' (`TPU_TOKEN_BUCKET_EXTRA` 4:8, MK buckets 4:8:16) + H1 (`VLLM_TPU_MK_HIER=1`, `VLLM_TPU_HXS_AR0ST=0`); kita5 LEVEL 611, car `c884a396` | Exos pre-patched tree `tree_494381f2c_pp` (the same map-dir as c7s1l7h1 `j-4a869a05`; served SRC `6516b80aad`, TREE `511247c0b21e90ca`), `Q38_FORM=hix` on both legs: the c7s1l7h1 create command with `CLIENT_CONCURRENCIES` 7 -> 6 and its own cold tag only (HIX800-35 pre-statement 2026-12-05T15:14:03Z) | `Q38_FORM=hixs` with `TPU_TOKEN_BUCKET_EXTRA=4:8:48:80:96:112:160:192:224`, MK buckets `4:8:16` in `VLLM_TPU_MEGAKERNEL`, `VLLM_TPU_MK_HIER=1`, `VLLM_TPU_HXS_AR0ST=0`, `CLIENT_CONCURRENCIES=6`, proxy `Q38_PROXY_FORM=exosimg` (the Exos image f1161cd65 proxy, blob `bc1e86d1b9`; on Exos the image file runs regardless of branch; J-PXIMG `j-31c71ed7`) | exact: `hixs` (form tree `aab7812c37`) == the served `_forms/hix`, file by file (J6 `j-2c187f4c-a276-4617-841d`); same map-dir tree as `j-4a869a05` (B4SCR-BUILD-1, 2026-12-06T08:09:52Z: `j-adc077e5` maps `tree_494381f2c_pp`) | stored render (Exos) |

Basis of the two rows added on 2026-12-08 (M from each job's desc unless marked):
- `j-44cce0d1`: thinking ON, golden AL k2 2.06 (`SYNTHETIC_ACCEPTANCE_LENGTH=2.06` on its cmd), IX prefill MTP k=1, run 2026-11-28 (3600 s, bench 3629.5 s, err 0). Re-posted 2026-12-08 20:15Z; guard J-CB81G4 `j-940c56e1` PASS on both sheets.
- `j-6bf11561` (the values of `j-69c8de71`): thinking ON (`ENABLE_THINKING=true`), synthetic AL 2.32 with decode MTP k3 (`SYNTHETIC_ACCEPTANCE_LENGTH=2.32`, `NUM_SPECULATIVE_TOKENS=3`), 3600 s window (duration 3627.77 s), 28659 of 30676 requests successful, records_error_dropped 0. Mtok/$ = 98822.71717 tok/s/chip x 3600 / 1.21e6 = 294.0180. The values come from the lane result.json (`/tmp/claude-q38/b2hc6/f3600/result.json`, sha256 prefix `ea83ab88`), because the published record of `j-69c8de71` itself carries a failed c184 summary (exit_code 1). Posted 2026-12-08 17:57:51Z on USER direction ahead of its exact-form gates; guard J-CB78G2 `j-1b1f2c84` PASS on both sheets.

Correction (2026-11-30): an earlier draft of this file gave `j-2cac7223` the form `q38f` = `3b578d14ad` + PAIRKV. That missed the
7-file Exos pre-patch its tree carried, so no dir on the branch equalled what it ran until `q38fx` was added (commit M5). This
point was posted before the branch-first rule.

Labels: "exact" means the form dir (or package dir) on this branch has the same git tree id as the code the point ran. "(I)" marks a
tree inferred from identical tarball bytes and the same form key as a sibling whose tree is measured (CURVE-AUDIT-1 1.5).

## Formerly posted (untagged for the all-FP8 sheets (USER direction 2026-12-08, runs.md MAIN 18:47:39Z): FP4 B1 `j-c275c999` and FP4 B5 `j-295c80c9` / `j-c3a81364`, done by 18:56:10Z; untagged when the B2-HC dash point `j-6bf11561` posted: C2-f `j-0e5adfa9` / `j-23d6b74d` / `j-fb22a973` on 2026-12-08 17:57:51Z; untagged by USER ruling 1.a: FP4-A B4 on 2026-12-07 23:03Z; untagged as dominated: FP4 B6 on 2026-12-02 18:44Z; they still re-run from this branch)

| Job | Point (Mtok/$ @ x, TTFT p90 s) | Topology, c, seats | Ran (tree, selector) | Re-run here with | Code equality | Recipe / params of record |
|---|---|---|---|---|---|---|
| `j-c275c999-8aa3-4c62-8a58` | 323.72 @ 98.28 (TTFT 5.47); untagged 2026-12-08 for the all-FP8 sheets (USER direction, runs.md MAIN 2026-12-08T18:47:39Z; done by 18:56:10Z, members 10 -> 7); the posted B1 point is now the FP8 record `j-44cce0d1` | 1P1D c212, d128 k2 / p14, FP4 decode | b7261403bd, Q38_FORM=b1 | `Q38_FORM=b1h0`, proxy `Q38_PROXY_FORM=legacy` (the pre-exosimg default proxy, blob `304fc5bd16`, which this point served as its default; the default is `46bde16b2f` since the exosimg commit) | exact: _forms/b1h0 == b7261403bd's _forms/b1 (tree 37473cc677) | stored render |
| `j-0e5adfa9-c8bc-4a08-82fe` | 284.01 @ 123.77 (TTFT 7.01); untagged 2026-12-08 17:57:51Z, dominated by the B2-HC dash point `j-6bf11561` 294.02 @ 133.56 (runs.md MAIN 2026-12-08T17:57:51Z, members 12 -> 10) | 1P1D c184, d64 k3 / p14 (C2 form) | 99b8276fa8, Q38_FORM=b1 | `Q38_FORM=b1f`, proxy `Q38_PROXY_FORM=legacy` (the pre-exosimg default proxy, blob `304fc5bd16`, which this point served as its default; the default is `46bde16b2f` since the exosimg commit) | exact: _forms/b1f == 99b8276fa8's _forms/b1 (tree 8a51b239c5) | stored render |
| `j-23d6b74d-e32c-4529-b83d` | 278.46 @ 123.97 (TTFT 5.05); untagged 2026-12-08 17:57:51Z, dominated by the B2-HC dash point `j-6bf11561` 294.02 @ 133.56 (runs.md MAIN 2026-12-08T17:57:51Z, members 12 -> 10) | 1P1D c176, d64 k3 / p14 (C2 form) | 99b8276fa8 (I: same tarball bytes as c184-f), Q38_FORM=b1 | `Q38_FORM=b1f`, proxy `Q38_PROXY_FORM=legacy` (the pre-exosimg default proxy, blob `304fc5bd16`, which this point served as its default; the default is `46bde16b2f` since the exosimg commit) | exact (as c184-f) | stored render |
| `j-fb22a973-bd48-48b4-932a` | 258.02 @ 126.38 (TTFT 4.30); untagged 2026-12-08 17:57:51Z, dominated by the B2-HC dash point `j-6bf11561` 294.02 @ 133.56 (runs.md MAIN 2026-12-08T17:57:51Z, members 12 -> 10) | 1P1D c160, d64 k3 / p14 (C2 form) | 99b8276fa8, Q38_FORM=b1 | `Q38_FORM=b1f`, proxy `Q38_PROXY_FORM=legacy` (the pre-exosimg default proxy, blob `304fc5bd16`, which this point served as its default; the default is `46bde16b2f` since the exosimg commit) | exact (as c184-f) | stored render |
| `j-295c80c9-b541-44e1-b4e8` | 110.54 @ 213.00 (TTFT 9.79); untagged 2026-12-08 for the all-FP8 sheets (USER direction, runs.md MAIN 2026-12-08T18:47:39Z; done by 18:56:10Z, members 10 -> 7) | GSC 1P1D c64, 16 decode seats, decode MTP k3 / prefill MTP k1 (prefill PP8, decode TP8 / DCP4), FP4 decode (routed experts, load-time requant FP8 -> FP4 e2m1, layers 3..46; prefill FP8), Z2 paired KV (`QWEN4_EXP_PACK_MAIN_KV=1`); car `14e3cc55`; B5 Z2SG z64; posted 2026-12-04 08:07Z | GSC map-dir `tree_stk_d588b04a28` (COMMIT `d588b04a28`, SRC `ae422209a8`, 16260 files), `Q38_FORM=q38fxp` on both legs (form-gate log: q38fxp n=10 on decode + prefill, plain q38f n=0) | `Q38_FORM=q38fxp`, proxy `Q38_PROXY_FORM=legacy` (the pre-exosimg default proxy, blob `304fc5bd16`, which this point served as its default; the default is `46bde16b2f` since the exosimg commit) | exact: the served `_forms/q38fxp` is git tree `e7c513f720`, the same tree as this branch's `_forms/q38fxp` (digest `aeb84fcd95bcb00d` / 654 files). `d588b04a28` sits on the PD branch's lineage, not this branch's; only the form tree and the shared files are claimed equal. Gate: served `244047d997` vs this branch's `9b0637d8c2` (names added only; disclosed). | stored render (GSC) |
| `j-c3a81364-e354-4173-a37e` | 88.65 @ 223.32 (TTFT 2.05); untagged 2026-12-08 for the all-FP8 sheets (USER direction, runs.md MAIN 2026-12-08T18:47:39Z; done by 18:56:10Z, members 10 -> 7) | GSC 1P1D c48, 16 decode seats, decode MTP k3 / prefill MTP k1 (prefill PP8, decode TP8 / DCP4), FP4 decode (routed experts, load-time requant FP8 -> FP4 e2m1, layers 3..46; prefill FP8), Z2 paired KV (`QWEN4_EXP_PACK_MAIN_KV=1`); car `bfce7b6f`; B5 Z2SG z48; posted 2026-12-04 08:07Z | as z64: map-dir `tree_stk_d588b04a28`, `Q38_FORM=q38fxp` on both legs (form-gate log: q38fxp n=10, plain q38f n=0) | `Q38_FORM=q38fxp`, proxy `Q38_PROXY_FORM=legacy` (the pre-exosimg default proxy, blob `304fc5bd16`, which this point served as its default; the default is `46bde16b2f` since the exosimg commit) | exact (as z64): served `_forms/q38fxp` tree `e7c513f720` == this branch's; gate `244047d997` -> `9b0637d8c2` disclosed. | stored render (GSC) |
| `j-b157161f-b75d-4283-ac5e` | 180.10 @ 169.53 (TTFT 7.43); untagged 2026-12-07 23:03Z by USER ruling 1.a (runs.md MAIN 2026-12-07T22:59:43Z and 23:03:47Z, members 12 -> 11), B4 empty on this sheet until an FP8 B4 point passes all gates | 1P1D c108, d32 k3 / p14, FP4-A | b7261403bd, Q38_FORM=b3 | `Q38_FORM=b3fa` | exact: _forms/b3fa == b7261403bd's _forms/b3 (tree fb68add9e6) | stored render |
| `j-2cac7223-f494-44fe-9944` | 56.71 @ 425.82 (TTFT 8.97); D2 0.0748; untagged 2026-12-02 18:44Z, dominated by hix c28s4 `j-4f7cc33d` | Exos 1P1D c28, d4 k3 / p8, FP4 decode | Exos tree `tree_475cf570b2_fp4mkasfix12`, Q38_FORM=q38f (that q38f = `3b578d14ad` + the 7 Exos `q38fpp1` pre-patched files) | `Q38_FORM=q38fx` | exact: _forms/q38fx (tree 8db034be2e) == that tree's _forms/q38f, file by file (blob ids measured on the VM) | stored render (Exos) |

## Points in flight, and points read but not posted (each posts only after `curve_postcheck.py` passes on the pushed head)

| Car (job) | Ran (both legs) | Re-run here with | Code equality on this branch |
|---|---|---|---|
| B2 llm-d canonical `q38-llmd-b2t-gsc-c` (`j-a5e14ab4-02eb-47b3-b1d8`, GSC 1P1D c184, d64 k3 / p14, FP8 (`Qwen/Qwen3.8-Flash-Next-FP8`), 8 chips, llm-d router, no toy proxy): **read, VALID, gate pair PASS, not yet posted; it posts as the llm-d SWAP for the B2-HC toy point `j-6bf11561` on both sheets (USER llm-d direction; MAIN GO 2026-12-08 23:38Z), only after `curve_postcheck_v5.py` passes on the pushed head**: 288.9769 Mtok/$ @ x 129.2941 (p90 interactivity; TTFT p90 6.689 s; window 3627.62 s; c184; 28220 ok of 30237, 2017 warm-up dropped, 0 errors; one generation), vs the toy point 294.02 @ 133.56 (-1.71 % y, -3.19 % x, disclosed). Gates of record: LB `j-97f41deb` 0.67 PASS and GSM `j-09d3f9e4` 0.9795 PASS (CDKSC); llm-d vs toy parity 0.996 / 0.984 | map-dir `tree_b1c77stk3_hcovl1` (the `j-69c8de71` tree: git archive `12a56806e4` minus the b1 `envs.py` and `vllm_adapter.py`, plus 3 HCOVL farm copies), `Q38_FORM=b1`, recipe `infx-qwen38-flash-agentx-disagg`; no proxy map-dir (`ROUTER=llmd`: the llm-d EPP routes) | `Q38_FORM=b1hcovl` on both legs plus the HC decode keys `TPU_QWEN4_HC_DECODE_FOLD=1`, `TPU_QWEN4_HC_DECODE_FUSED=1`, `TPU_QWEN4_HC_DECODE_INJECT_FOLD=1`, `TPU_QWEN4_HC_DECODE_TILE_ROWS=512`, `TPU_QWEN4_HC_DECODE_W1_OVL=h`, `TPU_QWEN4_HC_DECODE_W1_SCHED=1`, `TPU_QWEN4_HC_DECODE_WIDE=1`; `DECODE_MAX_NUM_SEQS=64`, `PREFILL_MAX_NUM_SEQS=14`, `NUM_SPECULATIVE_TOKENS=3`, `SERVE_ENABLE_THINKING=true`, `SYNTHETIC_ACCEPTANCE_LENGTH=2.32`, `CLIENT_CONCURRENCIES=184`, `DURATION=3600`; llm-d router `ROUTER=llmd`, `EPP_PROFILE=pd-soft-affinity`, `EPP_DECODE_PREFIX_WEIGHT=10`, `EPP_DECODE_SPILL_QUEUE_DEPTH=96`, `EPP_DECODE_KV_WEIGHT=2`, `EPP_DECODE_LOAD_WEIGHT=2`, `EPP_DECODE_QUEUE_WEIGHT=3`, `EPP_DECODE_RUNNING_WEIGHT=2`, EPP image `ghcr.io/llm-d/llm-d-router-endpoint-picker@sha256:d79fb878aeaf85a08fda41f6641d9522b2d066144aa618413e9759681ebf6779` | exact: `b1hcovl` (form tree `d55961eb2d`) == the served `tree_b1c77stk3_hcovl1` b1 form (J-B1HCO `j-eadb3a74` PASS: digest, import, gate, 3 mutants) |
| B6 canonical C25-DLF `q38-b6h-pdtc-c25s3-dlfc` (`j-eac2847b-fe84-4dee-906a`, Exos 1P1D c25, 3 decode seats, FP8 decode, 8 chips, hix form + DLF): **read, VALID, both exact-form gates PASS, guard PASS, not yet posted; it posts as a Pareto add above the hix line on both sheets (MAIN B6 post word 2026-12-09 00:28Z; POST GO 01:10Z), only after `curve_postcheck_v5.py` passes on the pushed head**: 51.7104 Mtok/$ @ x 478.2298 (p90 interactivity; TTFT p90 9.852 s; window 3626.84 s; c25; 4538 ok of 4813, 275 dropped, 0 error drops; one generation per leg); D2 maxshare 0.0940 (< 0.10). Gates of record (exact-form cold, Exos): GSM gsm-a rr3 `j-0dbb32e4` + gsm-b `j-3d9c0318`, reader `j-49263743`, PASS (em_strict 0.9788 / 0.9757, z 0.257, NOT-WEAKER); LB lb-a rr3 `j-b7fac75d` + lb-b `j-5f31136d`, read v4 `j-2696ef17`, PASS (0.660 / 0.640, pooled 0.650 vs bar 0.5223, z -0.149, NOT-WEAKER). Its env keys equal those of the posted c21s3 point `j-3a9ee439` except client concurrency 21 -> 25, the two startup timers 10800 -> 25200 s, and `VLLM_TPU_Q38_DLF=1` (DLF, the startup weight-load filter: which `mtp.*` shards are read; not a KV filter) on both legs. IX (IX lead reading of record, relayed by MAIN 2026-12-09 01:10Z): IX-legal levers; submission pending upstreaming of the hix form (Check 10), the same category as every `_forms`-tree point already posted (the non-DLF hix B6 included); fine as an internal dash point. DLF identity: CPU proof `j-6a9d9c39`; on-device Check 13 owed for submission. Client concurrency 21 -> 25 and the timers are free launch parameters | Exos DLF tree `tree_494381f2c_pp_dlf_d10bf4b1` (= `tree_494381f2c_pp` with the hix form's `spec_decode/eagle3.py` replaced by the DLF file, blob `df7f6e0f69`; served SRC `22fb8059c3` on both legs), `Q38_FORM=hix` on both legs; the image f1161cd65 proxy (`ROUTER=proxy`, no proxy override) | `Q38_FORM=hixsd` on both legs, proxy `Q38_PROXY_FORM=exosimg` (the Exos image f1161cd65 proxy, blob `bc1e86d1b9`; on Exos the image file runs regardless of branch; J-PXIMG `j-31c71ed7`); `VLLM_TPU_Q38_DLF=1` on both legs, `VLLM_TPU_HXS_AR0ST=1`, `TPU_TOKEN_BUCKET_EXTRA=48:80:96:112:160:192:224`, MK buckets `8:16`, `DECODE_MAX_NUM_SEQS=3`, `CLIENT_CONCURRENCIES=25`, `SYNTHETIC_ACCEPTANCE_LENGTH=2.32`, `DECODE_MTP=true`, `SERVE_ENABLE_THINKING=true`, prefill `cpu_bytes_to_use` 224000000000; every other key as the posted c21s3 point | exact: `hixsd` (form tree `bd116a90c0`) == the served `_forms/hix` of the DLF tree (J-HIXSD `j-e76feecb` PASS: digest, import, gate, 3 mutants); hixsd = hixs `aab7812c37` + the DLF `eagle3.py`, the one file the DLF tree changed |
| B6C canonical C14-DLF 1P2D `q38-hix800-1pnd-b6c-c14s1n2-h100` (`j-97cefb49-52f9-40b7-b61f`, Exos 1P2D c14: 1 prefill leg + 2 decode legs, 1 decode seat each, FP8 decode, 12 chips, hix form + DLF + L7' + H1, toy proxy (opener form, sticky decode routing), not llm-d): **read, VALID, both exact-form gates PASS, above every other team's thinking-ON + IX FP8 line at its x (+3.65 % over the best line, dongruizi-forge-trial10 20.90), PARETO-ADD and NOWORSE PASS on both sheets (it untags the HIX800 c7s1l7h1 `j-4a869a05` and c6s1l7h1 `j-adc077e5` points, which it beats on both axes), D2 PASS; it posts under the standing post grant (MAIN 2026-12-09 06:52Z), only after `curve_postcheck_v5.py` passes on the pushed head**: 21.6617 Mtok/$ @ x 599.3369 (p90 interactivity; TTFT p90 7.518 s; window 3607.57 s; c14; 2923 ok of 3078, 155 dropped, 0 error drops; generations 1-2 were runner preemptions before the bench, the whole window is inside generation 3); D2 per decode leg 0.0750 (decode-0) / 0.0983 (decode1), both < 0.10 (decode1 within 0.002 of the bar). Gates of record (exact-form cold, Exos): GSM gsm-a `j-0a062db3` + gsm-b rr3 `j-b38fe80c`, kit v9 reads r5 `j-efb468b9` / r6 `j-379080ce`, PASS (p_h 0.97877, z 0.522, NOT-WEAKER); LB lb-a rr6b `j-75a5df4d` (partner root exos19dgt) + lb-b rr5 `j-7e0c4132`, kit v10 reads r7 `j-ca9acd19` / r8 `j-a1f8cb15`, PASS (0.610 / 0.660, p_h 0.635 vs bar 0.52232, z -0.370, NOT-WEAKER). Its env keys equal those of the B6 canonical `j-eac2847b` (row above) except `DECODE_REPLICAS` 1 -> 2, `DECODE_MAX_NUM_SEQS` 3 -> 1, `CLIENT_CONCURRENCIES` 25 -> 14, L7' (`TPU_TOKEN_BUCKET_EXTRA` 4:8 added, MK buckets 8:16 -> 4:8:16), H1 (`VLLM_TPU_MK_HIER=1` added, `VLLM_TPU_HXS_AR0ST` 1 -> 0), the proxy keys `PROXY_DECODE_ROUTING=sticky` and `PROXY_DECODE_STICKY_MAX_INFLIGHT=0`, `Q38X_SERVED_PREFETCH=true`, `Q38X_VLLM_CACHE_ON_OUTPUTS=true`, and the two startup timers 25200 -> 10800 s. IX: hix form + DLF are IX-legal levers, submission pending upstreaming of the hix form (Check 10) (IX lead reading relayed by MAIN 2026-12-09 01:10Z); the L7' and H1 keys are IX-ADMISSIBLE (MAIN ruling 2026-12-05T11:47:00Z; IX lead readings relayed by MAIN 2026-12-08T06:28:21Z / 06:33:22Z); no IX ruling of record names `DECODE_REPLICAS=2`, the sticky proxy keys, `Q38X_SERVED_PREFETCH` or `Q38X_VLLM_CACHE_ON_OUTPUTS` (topology, routing and startup keys; the exact-form gates ran this form); fine as an internal dash point | Exos DLF tree `tree_494381f2c_pp_dlf_d10bf4b1` (the B6 tree: served SRC `22fb8059c3`; the same `--map-dir` string as `j-eac2847b`) on prefill, decode and decode1, `Q38_FORM=hix` on all three legs; proxy map-dir `proxymap_6cb36f86` onto the prefill's `examples/disagg`, whose `toy_proxy_server.py` is blob `0532c97577` (measured 2026-12-08T15:24:57Z), so the opener proxy ran, not the image f1161cd65 proxy (`ROUTER=proxy`) | `Q38_FORM=hixsd` on all three legs, proxy `Q38_PROXY_FORM=opener` with `PROXY_DECODE_ROUTING=sticky` and `PROXY_DECODE_STICKY_MAX_INFLIGHT=0`; `DECODE_REPLICAS=2`, `DECODE_MAX_NUM_SEQS=1`, `CLIENT_CONCURRENCIES=14`, `VLLM_TPU_Q38_DLF=1` on all legs, `VLLM_TPU_MK_HIER=1`, `VLLM_TPU_HXS_AR0ST=0`, `TPU_TOKEN_BUCKET_EXTRA=4:8:48:80:96:112:160:192:224`, MK buckets `4:8:16`, `SYNTHETIC_ACCEPTANCE_LENGTH=2.32`, `DECODE_MTP=true`, `SERVE_ENABLE_THINKING=true`, `Q38X_SERVED_PREFETCH=true`, `Q38X_VLLM_CACHE_ON_OUTPUTS=true`, recipe `exos-infx-qwen38-flash-agentx-disagg`; every other key as the B6 canonical `j-eac2847b` | exact: `hixsd` (form tree `bd116a90c0`) == the served `_forms/hix` of the DLF tree (J-HIXSD `j-e76feecb` PASS: digest, import, gate, 3 mutants); proxy: the served `toy_proxy_server.py` blob `0532c97577` == this branch's `examples/disagg/_q38_proxy_forms/toy_proxy_server_opener.py` |
| cbsp2 llm-d B6C25 SPF canonical `q38-llmdx-b6c25-cbsp` (`j-a5bd2d48-0f9d-44f9-acb6`, Exos 1P1D c25, 3 decode seats, FP8 decode, 8 chips, hix form + DLF, llm-d router, no toy proxy): **read, VALID, above every other team's thinking-ON + IX FP8 line at its x (+69.91 % over the best line), PARETO-ADD and NOWORSE PASS on both sheets, D2 PASS; it posts as the llm-d SWAP for the B6 toy canonical `j-eac2847b` on both sheets (MAIN, 2026-12-09 06:22Z: post under the standing grant once the GSM gate passes), only after `curve_postcheck_v5.py` passes on the pushed head**: 51.8014 Mtok/$ @ x 481.9055 (p90 interactivity; TTFT p90 9.712 s; window 3624.56 s incl. drain; c25; 0 error drops; the whole 3600 s window is inside generation 3, two pre-bench generations were lost on Exos), vs B6 51.7104 @ 478.2298 (+0.18 % y, +0.77 % x). D2 maxshare 0.0941 (< 0.10; its only decode). Gates of record (exact-form cold, Exos): GSM pair gsm-a `j-cb934b2f` + gsm-b rr2 `j-e273cde0-c5ce-43ba-93e3` PASS (judge v4l3, read `j-3f49c65e`: both arms strict 0.975739 at n_eff 1319, two-sigma NOT-WEAKER, z -0.000); LB re-read v4l3 `j-1f520702` PASS (z -0.149). IX: thinking ON, MTP K=3 at the golden synthetic acceptance length 2.32, canonical 3600 s window, FP8 weights and KV, llm-d router; IX-legal levers; submission pending upstreaming of the hix form (Check 10) | Exos DLF tree `tree_494381f2c_pp_dlf_d10bf4b1` (the B6 tree: the same map-dir on both legs, served SRC `22fb8059c3`), `Q38_FORM=hix` on both legs; no proxy map-dir (`ROUTER=llmd`: the llm-d EPP routes) | every key of B6 `j-eac2847b` except its router `ROUTER=proxy`, so `Q38_FORM=hixsd` and `VLLM_TPU_Q38_DLF=1` on both legs, `CLIENT_CONCURRENCIES=25`, `SYNTHETIC_ACCEPTANCE_LENGTH=2.32`, `DECODE_MTP=true`, `SERVE_ENABLE_THINKING=true`; llm-d router `ROUTER=llmd`, `EPP_PROFILE=pd-soft-affinity`, `EPP_DECODE_PREFIX_WEIGHT=10`, `EPP_DECODE_SPILL_QUEUE_DEPTH=96`, `EPP_DECODE_KV_WEIGHT=2`, `EPP_DECODE_LOAD_WEIGHT=2`, `EPP_DECODE_QUEUE_WEIGHT=3`, `EPP_DECODE_RUNNING_WEIGHT=2`, EPP image `us-central1-docker.pkg.dev/cloud-tpu-inference-test/shriharim-sglang/llm-d-router-endpoint-picker@sha256:d79fb878aeaf85a08fda41f6641d9522b2d066144aa618413e9759681ebf6779` (an Artifact Registry copy of the ghcr.io image, same digest); plus two startup / placement keys, `Q38X_SERVED_PREFETCH=true` (served weight prefetch) and `Q38X_DECODE_HOST_ANY=true` | exact: `hixsd` (form tree `bd116a90c0`) == the served `_forms/hix` of the DLF tree (J-HIXSD `j-e76feecb` PASS), as for B6 |
| R7 car 3 T37j `q38-s4pk-p6d-c168s4` (`j-7fe3907d-f585-45bb-a3f5`, 1P6D c168, 4 decode seats, PP8 prefill, FP8 decode with `QWEN4_EXP_PACK_MAIN_KV=1`, 28 chips, toy proxy (opener form)): **read, VALID (read of record S4PK-RD 2026-11-30 16:07Z), posted on the PD sheet since 2026-12-01 03:44Z; on this sheet it is above every other team's thinking-ON + IX FP8 line at its x (+83.25 % over the best line, dongruizi-forge-trial10 48.19; J-CB94Q1 `j-50f4f1ae`), PARETO-ADD with no untag and NOWORSE PASS (J-CB93G1 `j-b6f1a896`), D2 PASS; it posts on 1125 as a Pareto add (FP8TOP-PORT-6, MAIN 2026-12-09 07:32Z), only after `curve_postcheck_v5.py` passes on the pushed head**: 88.31 Mtok/$ @ x 413.46 (p90 interactivity; TTFT p90 6.517 s; benchmark 3624.62 s; c168; 0 errors; one generation). D2 maxshare 0.0877 (max over its 6 decodes, all < 0.10). Gates of record (exact form G4-pk): GSM `j-d8f8dbe7` + LB `j-df394f91` PASS. IX: thinking ON, MTP at the golden synthetic acceptance length 2.32 (measured AL 2.3166-2.3169), canonical 3600 s window, FP8; `QWEN4_EXP_STATIC_POOL_FILL=1` on the prefill leg is IX-legal per the IX lead (2026-12-09: a KV-capacity knob of the `gpu_memory_utilization` class that sizes the paged KV pool to the budgeted HBM and changes no value or computation), on the conditions that it fits real HBM with no OOM or extra preemption (one generation, Succeeded exit 0; no OOMKill is inferred, pod events not read), that it is stated in the recipe and measured as configured, and that an actual IX submission ships the code in the published image (not `_forms`) with its own eval of the exact config | `5626375c76`: prefill `Q38_FORM=b3`, decode `Q38_FORM=q38f` + `QWEN4_EXP_PACK_MAIN_KV=1`, proxy tree `cc23d50903` (as its PD-sheet row) | prefill `Q38_FORM=b3f`, decode `Q38_FORM=q38fpk`, proxy `Q38_PROXY_FORM=opener` (same env otherwise; stored render) | exact: `b3f` == `97d3b886fa`, `q38fpk` == `6057773e72`, opener == blob `0532c97577` (the same trees as on the PD branch head) |
| R5 car 1b T37l `q38-s8pk-p4d-c208s8` (`j-1e2374fb-1961-42b6-a742`, 1P4D c208, 8 decode seats, PP8 prefill, FP8 decode with `QWEN4_EXP_PACK_MAIN_KV=1`, 20 chips, toy proxy (opener form)): **read, VALID, posted on the PD sheet since 2026-12-01 03:44Z; on this sheet it is non-dominated (no member has both a higher x and a higher Mtok/$) and above every other team's thinking-ON + IX FP8 line at its x (+93.48 % over the best line, dongruizi-forge-trial10 75.48; J-CB99Q1 `j-e3abc06b`), D2 PASS; it posts on 1125 by the USER's EDIT under the USER post rule of 2026-12-09 (non-dominated on this sheet + above every other team's TPU line at its x + gates; our own chord does not apply), ahead of this docs commit on USER direction, and `curve_postcheck_v5.py` is re-run on the pushed head**: 146.03 Mtok/$ @ x 319.03 (p90 interactivity; TTFT p90 9.179 s; benchmark 3626.49 s; c208; 1 error-dropped record; one generation). D2 maxshare 0.0707 (max over its 4 decodes, all < 0.10). Gates of record (exact form G2-pk, prereg `q38_pkg_s8`): GSM `j-aab77d1d` + LB `j-b8b67ca5` PASS (car 1b's per-pod env equals car 1's apart from salt and cache key). IX: thinking ON, MTP at the golden synthetic acceptance length 2.32, canonical 3600 s window, FP8; `QWEN4_EXP_STATIC_POOL_FILL=1` on the prefill leg is IX-legal per the IX lead on the same conditions as R7 (row above) | `5626375c76`: prefill `Q38_FORM=b3`, decode `Q38_FORM=q38f` + `QWEN4_EXP_PACK_MAIN_KV=1`, proxy tree `cc23d50903` (as its PD-sheet row) | prefill `Q38_FORM=b3f`, decode `Q38_FORM=q38fpk`, proxy `Q38_PROXY_FORM=opener` (same env otherwise; stored render) | exact: `b3f` == `97d3b886fa`, `q38fpk` == `6057773e72`, opener == blob `0532c97577` (the same trees as on the PD branch head) |
| R6 car 1 T36x `q38-s8pk-p4d-c192s8` (`j-420f9399-7171-497c-9a23`, 1P4D c192, 8 decode seats, PP8 prefill, FP8 decode with `QWEN4_EXP_PACK_MAIN_KV=1`, 20 chips, toy proxy (opener form)): **read, VALID, posted on the PD sheet since 2026-12-01 03:44Z; on this sheet it is non-dominated (no member has both a higher x and a higher Mtok/$) and above every other team's thinking-ON + IX FP8 line at its x (+89.52 % over the best line, dongruizi-forge-trial10 74.39; J-CB99Q1 `j-e3abc06b`), D2 PASS; it posts on 1125 by the USER's EDIT under the USER post rule of 2026-12-09 (non-dominated on this sheet + above every other team's TPU line at its x + gates; our own chord does not apply), ahead of this docs commit on USER direction, and `curve_postcheck_v5.py` is re-run on the pushed head**: 140.99 Mtok/$ @ x 322.78 (p90 interactivity; TTFT p90 6.674 s; benchmark 3620.14 s; c192; 0 error-dropped records; one generation). D2 maxshare 0.0751 (max over its 4 decodes, all < 0.10). Gates of record (exact form G2-pk, prereg `q38_pkg_s8`): GSM `j-aab77d1d` + LB `j-b8b67ca5` PASS (R6 is car 1, the gate's own form). IX: thinking ON, MTP at the golden synthetic acceptance length 2.32, canonical 3600 s window, FP8; `QWEN4_EXP_STATIC_POOL_FILL=1` on the prefill leg is IX-legal per the IX lead on the same conditions as R7 (row above) | `5626375c76`: prefill `Q38_FORM=b3`, decode `Q38_FORM=q38f` + `QWEN4_EXP_PACK_MAIN_KV=1`, proxy tree `cc23d50903` (as its PD-sheet row) | prefill `Q38_FORM=b3f`, decode `Q38_FORM=q38fpk`, proxy `Q38_PROXY_FORM=opener` (same env otherwise; stored render) | exact: `b3f` == `97d3b886fa`, `q38fpk` == `6057773e72`, opener == blob `0532c97577` (the same trees as on the PD branch head) |
| A3 / HHB3 a3 `q38-b6h-hhb3-c32-a3` (`j-6b68cdbb-f0e1-4ed5-9b0d`, Exos 1P1D c32, FP8, 8 chips, llm-d router, no toy proxy): **read, VALID, exact-form gates PASS (GSM8K `j-b8258b53` 0.98029, LongBench-v2 `j-b3d75d7d` 0.687873), D2 PASS (0.0771), L6 audit PASS (`j-fc5c9b13`), IX keys 0 of 14 (no `MK_MOE_AR2D` / `MK_MOE_E7`); non-dominated on this sheet and above every other team's thinking-ON + IX FP8 line at its x (+73.81 % over the best line, dongruizi-forge-trial10 34.76; J-CB101Q1 `j-43868aa0`); posted on 1125 and 1118 by the USER's EDIT 2026-12-09 20:49:30-20:51:31Z (USER override of the postcheck hold), untagging hix c32s4-r2 `j-85a59853` and c28s4 `j-4f7cc33d`; `curve_postcheck_v6.py` runs on the pushed head after this commit, and one served replicate from this branch confirms it (NOWORSE vs this point)**: 60.4088 Mtok/$ @ x 463.32794 (p90 interactivity; TTFT p90 8.552 s; window 3611.61 s; c32; 0 error drops) | hhb commit `8f648f1ec8` `src` (tree `a81040c440`) mapped as `src`, image `vllm:caojx-qwen38-flash-1130-ee81da1c52-tpu020`; `Q38_FORM=hix` was set but inert (that tree has no form gate) on prefill and decode | `Q38_FORM=hhb` on both legs; ROUTER=llmd, EPP_PROFILE=pd-soft-affinity, EPP_DECODE_PREFIX_WEIGHT=10, EPP_DECODE_SPILL_QUEUE_DEPTH=96, EPP image us-central1-docker.pkg.dev/cloud-tpu-inference-test/shriharim-sglang/llm-d-router-endpoint-picker@sha256:d79fb878aeaf85a08fda41f6641d9522b2d066144aa618413e9759681ebf6779; SERVE_ENABLE_THINKING=true, SYNTHETIC_ACCEPTANCE_LENGTH=2.32; every other key as the A3 params of record `params_hhb3_c32_a3.txt` (sha256 `caef138f`, launcher `q38_launch_hhb3_c32_a3.sh` `3a2adb74`); keep `VLLM_TPU_EXPERIMENTAL_USE_RUST`, `VLLM_USE_RUST_FRONTEND` and `CDK_MEMLOG` unset | exact: `_forms/hhb` == `8f648f1ec8:src` (tree `a81040c440`, 1097 files) byte for byte; DISCLOSED: the head `src/sitecustomize.py` runs instead of the served `7e57a1543f` (R-SITE, MAIN 2026-12-09T20:55:29Z, with J-A3FORM p4=0 + envkeys=0), and the served package `__init__` `77e7423cc9` runs behind the head form gate (R-GATE) |
| HIX800 c7s1 `q38-hix800-lad-c7s1-h224` (`j-4075c083-1470-4da0-91b8`, Exos 1P1D c7, 1 decode seat): **read, DESC-VALID, not posted**: 14.32 Mtok/$ @ x 574.09 (TTFT p90 7.42 s; 3603 s; c7; 76 dropped, 0 errors; M, cdk job desc), the x-extension of the hix line (our top was x 450.80). Posts only after D2 < 0.10, its own exact-form GSM8K + LongBench gate pair at 1 seat, and `curve_postcheck.py` on the pushed head | Exos pre-patched tree `tree_494381f2c_pp` (`494381f2cf` + the Exos pre-patch of HIX-BUNDLE-5 `j-19bbebf6`; served SRC `6516b80aad`, TREE `511247c0b21e90ca`), `Q38_FORM=hix` on both legs: the posted hix s4 form (`VLLM_TPU_MK_L47_FOLD=1`, `VLLM_TPU_HXS_LEAN_DRAFT=1`, FP8 decode) with only decode seats 4 -> 1, client concurrency 32 -> 7, salt and name changed (HIX800 ladder note `5ffab5e8`) | `Q38_FORM=hixs`, proxy `Q38_PROXY_FORM=exosimg` (the Exos image f1161cd65 proxy, blob `bc1e86d1b9`; on Exos the image file runs regardless of branch; J-PXIMG `j-31c71ed7`) | exact: `hixs` (form tree `aab7812c37`) == the served `_forms/hix`, file by file (J6 `j-2c187f4c-a276-4617-841d`); same map-dir tree as `j-85a59853` (render-time TREE pin equal) |
| F16 r2 `q38-jxexos2-sheet-x-c56s16-h224-fp4-r2` (`j-d9ca650f-4165-4046-85e9`, Exos): **read, VALID, not posted**: 101.65 Mtok/$ @ x 214.63 (TTFT p90 6.17 s); D2 FAIL (draft-KV rows zeroed / landed = 0.509, bar < 0.10). Same form dirs as r1; only the salt and the name changed. | Exos tree `tree_475cf570b2_fp4mkasfix12`, `Q38_FORM=q38f` | `Q38_FORM=q38fx` | exact: `q38fx` == that tree's `q38f` file by file (measured on the VM) |
| F12 `q38-jxexos2-sheet-x-c48s12-h224-fp4` (`j-b51183e2-7ab2-4597-bc91`, Exos): **read, VALID, not posted**: 86.33 Mtok/$ @ x 246.79 (TTFT p90 5.20 s); D2 FAIL (0.353, bar < 0.10) | Exos tree `tree_475cf570b2_fp4mkasfix12`, `Q38_FORM=q38f` | `Q38_FORM=q38fx` | exact: `q38fx` == that tree's `q38f` file by file (measured on the VM) |
| F16 r1 `q38-jxexos2-sheet-x-c56s16-h224-fp4` (`j-751ce8a7-0c8a-4a9f-9079`, Exos): **VOID-INFRA**, no data (the A0 memory guard stopped the prefill leg: MemAvailable 540.1 GiB, other jobs' leftovers on the host) | Exos tree `tree_475cf570b2_fp4mkasfix12`, `Q38_FORM=q38f` | `Q38_FORM=q38fx` (its code; the run itself is void) | as F16 r2 |
| s24 `q38-fp4a-b3fp4d-c80s24` (FP4-A form at 24 decode seats, c80, 8 chips; filed 2026-12-01 03:10Z, job id added when created) | `Q38_FORM=b3` at M5 `937074d386` (dir `fb68add9e6`), decode `VLLM_TPU_FP4_DECODE_EXPERTS=1`; proxy tree `cc23d50903`; car file of record sha256 `73b3dc17` | `Q38_FORM=b3fa`, proxy `Q38_PROXY_FORM=opener` | exact: `b3fa` == `fb68add9e6` |
| Q8 `q38-jxexos2-sheet-x-c20s3-h224-fp4` (Exos 1P1D c20, 3 decode seats, FP4 decode; filed 2026-12-01 03:57Z, job id added when created) | Exos tree `tree_475cf570b2_fp4mkasfix12` (tree E), `Q38_FORM=q38f`: the FP4 B6 r2 car of record (`j-2cac7223`) with only decode seats 4 -> 3, client concurrency 28 -> 20, salt and name changed; car file of record sha256 `95faeb49` | `Q38_FORM=q38fx` | exact: `q38fx` == that tree's `q38f` file by file (measured on the VM) |
| Q8 `q38-jxexos2-sheet-x-c12s2-h224-fp4` (Exos 1P1D c12, 2 decode seats, FP4 decode; filed 2026-12-01 03:57Z, job id added when created) | as c20s3, with decode seats 4 -> 2 and client concurrency 28 -> 12; car file of record sha256 `d7643c35` | `Q38_FORM=q38fx` | exact (as c20s3) |

The s24 car's exact-form gate pair GFA-24 (`q38-fp4a24gate-gsm` / `q38-fp4a24gate-lb`, prereg `2033bf8b`) is filed. Gates are not
points. The s24 car posts only after GFA-24 passes and `curve_postcheck.py` passes on the pushed head.

The s24 car's proxy is tree `cc23d50903`. Its `toy_proxy_server.py` (blob `0532c97577`) is byte-identical to this branch's
`examples/disagg/_q38_proxy_forms/toy_proxy_server_opener.py`, so re-run with `Q38_PROXY_FORM=opener`. The Exos rows ran
the proxy file baked into image f1161cd65 (blob `bc1e86d1b9`, upstream `83702a31ad`, replaced upstream in `de4ea2c9fc`; measured by J-PXIMG
`j-31c71ed7`), not the repo default `304fc5bd16` (corrected 2026-12-06). On Exos that image file runs regardless of branch; elsewhere re-run it with
`Q38_PROXY_FORM=exosimg` (stored as `examples/disagg/_q38_proxy_forms/toy_proxy_server_exosimg.py`).

The two Q8 cars extend the line above x 425.82. Main accepted tree E for them with disclosure (2026-12-01 ~03:4xZ). A seat
count is a new exact form, so each Q8 car needs its own exact-form gate pair, built only after the car reads VALID with
D2 < 0.10 and adds to the Pareto line. D2 at 2-3 decode seats is not yet measured. `j-2cac7223` is posted on both sheets;
a Q8 point that posts on the PD sheet too gets a row in that branch's file in the same push.

## Non-dash cars on this branch's code (notes only; never posted)

These cars measure step time or a seat form for a lever decision. They are not curve points and never post. They are listed so
the code each one runs is on record.

- B1 STEP `q38-b1climb-step-h0` / `q38-b1climb-step-b` (B1-CLIMB; Exos bench4, 4 chips each; filed 2026-12-01 03:58Z; car
  files sha256 `6f1d5955` / `0b4a72f3`): device step picture of the h0 decode env (arm h0) against every lever off (arm b) at
  240-352 rows. Tree: the frozen bench tree `tree_dstksv6_b7261403bd` (main: content-equivalent for B1-CLIMB DEV cars), form
  `b1` (h0's form, tree `37473cc677`, frozen here as `b1h0`; that the bench tree's `b1` dir equals it is not measured here).

## D2: draft-KV zeroed share (disclosure)

D2 is the share of draft-KV rows a decode zeroed out of the rows that landed (`rows_zeroed / rows_landed` on the 'Qwen PD F2
draft KV' log line; a conversation that leaves its owner decode loses its draft KV). **Rule from 2026-12-01 (user ruling
03:3xZ): every new post on either curve needs D2 < 0.10.** Points already posted above 0.10 stay posted with this disclosure
and are replaced as re-runs with the zeroing fix land.

| Posted job | D2 | Source |
|---|---|---|
| `j-c275c999` (h0) | **0.5948** (over the bar, disclosed) | FILLRD-3 audit 2026-12-01 (M; in-pod reader `j-4e2d1860`) |
| `j-b157161f` (FP4-A) | **0.1447** (over the bar, disclosed) | FILLRD-3 audit 2026-12-01 (M; in-pod reader `j-4e2d1860`) |
| `j-4f7cc33d` (hix c28s4, Exos) | 0.0736 | `q38-cpu-d2rd-b6q8hix1` `j-14c7fca6` PASS of record (B6HIX-CLIMB-6, 2026-12-01 09:17Z; 122 D2 lines) |
| `j-85a59853` (hix c32s4-r2, Exos) | 0.0802 | in-pod reader `j-48be4711` PASS (B6HIX-CLIMB-13, 2026-12-02 00:20Z; 122 D2 lines) |
| `j-0e5adfa9` (C2-f c184) | **0.3028** (over the bar, disclosed) | B1-CLIMB 2026-12-01 (M; in-pod reader `j-4e2d1860`) |
| `j-23d6b74d` (C2-f c176) | **0.2872** (over the bar, disclosed) | B1-CLIMB 2026-12-01 (M; in-pod reader `j-4e2d1860`) |
| `j-fb22a973` (C2-f c160) | **0.2616** (over the bar, disclosed) | B1-CLIMB 2026-12-01 (M; in-pod reader `j-4e2d1860`) |
| `j-295c80c9` (Z2SG z64, GSC) | 0.05669 | B5-CLIMB-31 READ OF RECORD 2026-12-03 06:10Z (reader gscrd v1w2 `bb7e6a92` under the LOCKED addendum `b0b6faf3`; GSC route through Cloud Logging per main's GSC D2 route rule of 2026-12-03 08:50Z; never the GCS decode object) |
| `j-c3a81364` (Z2SG z48, GSC) | 0.05603 | same read (B5-CLIMB-31 06:10Z) |
| `j-d8f737a6` (HIX800 c14s2, Exos) | 0.0837 | in-pod reader `d2rd-b6lad40` `j-94023480` PASS of record (B6HIX-CLIMB-42, 2026-12-05 05:38Z; decode-0 pod, 122 F2 lines; D2 = 706992 / 8448619; reader selftest 17/17 + 9/9 mutants) |
| `j-3a9ee439` (HIX800 c21s3, Exos) | 0.0820 | in-pod reader `d2rd-b6lad40` `j-94023480` PASS of record (B6HIX-CLIMB-42, 2026-12-05 05:38Z; decode-0 pod, 122 F2 lines; D2 = 980144 / 11950973; reader selftest 17/17 + 9/9 mutants) |
| `j-4a869a05` (HIX800 c7s1l7h1, Exos) | 0.0704 | reader `j-6e465394` (parasim-cpu) PASS of record (HIX800-33, 2026-12-05 10:06Z; decode-0 Z/L = 301088 / 4274898, 116 D2 lines; created outside a create slot, disclosed) |
| `j-adc077e5` (HIX800 c6s1l7h1, Exos) | 0.0582 | reader `j-50e4fb60` (parasim-cpu) PASS of record (HIX800-36, 2026-12-05 18:51Z; decode-0 Z/L = 226320 / 3889843, 118 D2 lines) |

The values marked 'in-pod reader `j-4e2d1860`' were re-read inside a CDK CPU pod by `q38-cpu-d2rd-r1` =
`j-4e2d1860-8d43-4f47-9571` (FILLRD-4, 2026-12-01 04:32Z) from each job's own decode logs; each one equals the earlier
streamed read.

Every posted row of this sheet now has a D2 value. F16 r2 and F12 above read 0.509 / 0.353 and are not posted.

## Gate disclosures for posted points

### `j-44cce0d1` (B1 FP8 record, 1P1D c212, 317.50 @ 93.84): gates of record b9
- b9 gsm PASS `j-8dee8136` (2026-11-28T13:14:22Z) and b9 lb PASS `j-5274390f` (2026-11-28T17:07:55Z), ruled at 2026-11-28T17:08:26Z to cover the b0 cars; `j-44cce0d1` is the b0 car `q38-dstk-b1c2-c212-b0`.
- Re-posted 2026-12-08 20:15Z (packages 1125 `b62c8be9`, 1118 `1cda25ec`; guard J-CB81G4 `j-940c56e1` VALID). Basis golden AL k2 2.06 with MTP k=1 prefill (2026-11-28), disclosed.

### `j-6bf11561` (B2-HC dash point for `j-69c8de71`, CDKSC 1P1D c184, 294.02 @ 133.56): posted ahead of its exact-form gates on USER direction
- Posted 2026-12-08 17:57:51Z on USER direction ahead of the exact-form gates, to be pulled if a gate fails. The default-cluster gate pair named at post time (`j-4b8c4710` / `j-7da5c33c`) was deleted and replaced by the CDKSC pair below (runs.md MAIN 2026-12-08T18:56:10Z).
- CDKSC gate pair of the exact form (read by B2-HC-10; runs.md MAIN 2026-12-08T19:51:40Z): LongBench `j-c9699f97` PASS (0.67, all rows); GSM8K `j-33824dab` accuracy 0.97726, TWOSIGMA PASS, but VOID-ENGAGE-E (draft cache 0 cached_loads of 870), so the pair is not a formal PASS. MAIN ruling 19:51:40Z: the point stays posted with this disclosure, since no accuracy row failed; one GSM-leg re-run of the exact form is owed for E-ENGAGE.
- B2-HC-10 (2026-12-08T19:52:43Z, M): the GSM8K gate traffic has no reusable prefix (each document opens with a different few-shot question; the prefill prefix cache hit 0 of 1,633,923 queried tokens), so the draft cache cannot hit on that traffic by construction. The E-ENGAGE question is still open (U).

### `j-4f7cc33d` (hix c28s4, Exos 1P1D c28, 57.69 @ 450.80): fold and PACK disclosures of its gate pair `q38_jxv3gx28hx`

Copied byte for byte from its post package `post_b6hixc28_v2.sh` (sha256 `d377009a`), disclosures (D2) and (D11). The gate pair passed
on both legs (gsm 2026-12-01, lb r2 2026-12-02).

```text
MK_L47_FOLD (VLLM_TPU_MK_L47_FOLD=1) is a fold, not a removal: model layer 47 (the 12th QSA layer) runs inside the whole-step decode kernel (layers 3..47) instead of after it; its KV / index-key writes and the MTP draft's shared-selection sink input are produced from the kernel's export with the stock writers; no layer, op or write is dropped (C, qwen38_l47fold.py docstring at 494381f2cf; a line-by-line no-removal audit is I). Equal precision; exactness vs fold-off is not claimed bitwise. It is covered by the exact-form cold 2-sigma gate pair q38_jxv3gx28hx of the shipped combination (GSM8K 1319 items x 2 arms, LongBench-v2 100 items x 2 arms, real AL, thinking ON; AG-1 vs the reused R2128 bases and TWOSIGMA vs the X FP8 twin), run on cloud-tpu-shared-capacity-gsc (Exos refuses EVAL) with the car's server legs byte-equal to its default twin apart from the cold salt and real AL, the GSC delta being load path only; the fold's call-time path log 'q38 L1-L47F whole step: layers 3..47 in one kernel' was required on the decode leg of every gated arm (HIXPATHROWS, Cloud Logging COVER=FULL). The MTP draft program is unchanged by L47_FOLD. VLLM_TPU_HXS_LEAN_DRAFT=1 is ON as shipped and has its own bitwise proof (LEANPROOF v3, j-04ec08c8). Both keys ship as recipe params on the pinned map-dir tree 494381f2cf (POST 6516b80aad), not a baked image.
(D11) PACK disclosure (post-data, 2026-12-01): the gate pair q38_jxv3gx28hx compares the hix stack, whose decode runs QWEN4_EXP_PACK_MAIN_KV=0 (unset in params x_c28h 8d942a06; hix envs default '0'), against the reused R2128 record base arms gsm j-c6fd1a16 / j-a86cd68f and lb j-32625492 / j-278293f2 (params 85834b4b), whose decode ran QWEN4_EXP_PACK_MAIN_KV=1 (paired main-KV page layout; B5-CLIMB-11, 2026-12-01T17:14:56Z). This base-vs-stack delta was not declared in prereg ca8c7347 or addendum H-GSC-1. The key changes only the KV page layout and is believed lossless, which is not proven bitwise (U). It affects only the AG-1 comparison against the base; the TWOSIGMA reference (X FP8 G1 stack arms) is PACK=0 like the stack (I). Under main's ruling (A) of 17:15Z, decode PACK=1 is accepted as the disclosed R2128 base form, and the gate verdict is unchanged.
```

### `j-85a59853` (hix c32s4-r2, Exos 1P1D c32, 59.48 @ 449.59): same gate pair as c28s4

Its server env is byte-identical to c28s4's (only client concurrency 28 -> 32, salt and name differ), so the gate pair
`q38_jxv3gx28hx` and the fold and PACK disclosures above cover it unchanged.

### `j-295c80c9` (Z2SG z64, GSC 1P1D c64, 110.54 @ 213.00) and `j-c3a81364` (Z2SG z48, GSC 1P1D c48, 88.65 @ 223.32): gate v3 pair x56z3 / x48z3 and the post disclosures (formerly posted: both untagged 2026-12-08 for the all-FP8 sheets)

Posted 2026-12-04 08:07Z by main with the post package `post_z2sg_1125_v2.sh` (sha256 `def6d57c`; EDIT wrapper `d35a21dc`). A
tag-driven sheet row has no note field, so the disclosures live here and in main's POSTED line. The note texts are
DASHCHK v1 s4.1 / s4.2 (`efa5e84a`) verbatim, each with the 'KV layout' line of DASHCHK v2 s4 (`5e0b765d`) added after
'Config:', as DASHCHK v2 s4 directs. The wrong-label line (bench-json metadata fp8 / none) stays until the recipe fix
(user item 22) lands.

```text
FP4 (decode) | draft exclusion by source + attach-range evidence; no explicit line
q38-1p1d-curve-1125 + j-295c80c9-b541-44e1-b4e8 (B5, Z2SG z64, q38-b5c-z2sg-c64s16-h224-fp4-gsc): 110.54 Mtok/$ @ x 213.00, TTFT p90 9.79 s, D2 0.0567. Untag: none.
Config: 1P1D on GSC, 8 chips (prefill PP8, decode TP8 / DCP4); form q38fxp on both legs; Z2 paired KV (decode QWEN4_EXP_PACK_MAIN_KV=1); FP4 routed experts on decode only (load-time requant FP8 -> FP4 e2m1, layers 3..46; prefill FP8); 16 decode seats, c64.
KV layout: Z2 paired KV (QWEN4_EXP_PACK_MAIN_KV=1). IX rules are silent on KV layout; PACK_MAIN_KV is a pure FP8 layout change (refuses non-FP8 main KV, excludes the MTP draft layers; pool_layout.py l.233-249 at d588b04a28); stored-bytes identity proven on CPU (PKVB j-d64c6c3e, 7/7 rows, 8/8 mutants); byte identity under TPU Mosaic compilation not separately proven; accuracy gates v3 PASS on the TPU runs.
IX basis: thinking ON; golden synthetic AL 2.32 (decode MTP k3); prefill MTP drafter k1; canonical 3600 s, 10 warm-up per lane, 0 errors.
Gates: gate v3 PASS OF RECORD on both gate cars (x56z3 = this 16-seat form; x48z3 = 12 seats). LongBench-only scope by user decision on 12-02; GSM = the 12-01 Z2 GSM legs, PASS of record, not re-run. 2-sigma floor = the 4-seat G1 FP8 X twin bar (LB 0.52232). The gate ran at c24; this point is at c64.
Gate disclosures:
 (1) The Z2OFF completeness test (z2offc_clq_v1.sh ac49a0a5) was written after the r2 counts were seen. It is supplementary evidence only; the verdict of record is the prereg-literal r2 clq counts.
 (2) Both gate preregs cite scratch/fp4read/gscacc/acc1/tree/gscacc.py, a path that does not exist. The sha pin 80243ca8 is correct and is the file scratch/fp4read/gscgate/acc1/tree/gscacc.py.
 (3) The z3 gate cars were judged under the z2 judge variant names (x48z2 / x56z2), as each prereg states.
 (4) Procedure slips, none affecting a read of record:
     - B5-34 started the r1 Z2 rows before the logs were complete (COVER=LIVE). They were not used; r2 re-ran them with a guard.
     - B5-34 first started one judge gate with POST=60. It was stopped before the judge ran and restarted with POST=25.
     - B5-35 made one read-only job desc at 10:23:27Z inside the TRAIN-OPS-150 BLACKOUT.
Other caveats:
 - TTFT p90 9.79 s is 0.21 s under the 10 s bar and above the 8.5 s dash-bound target.
 - One prefill Traceback at 03:49:50Z, during teardown after the job ended at 03:46:53Z. It is outside the bench window.
 - NOWORSE fails (the point is below our drawn 1125 line). It is waived by the user's 11-30 gap-point ruling.
 - The point is below the B5 competitor points 113.27 @ 225.37 (q38f-1124-final) and 112.33 @ 223.41 (curveox-cloud). Neither competitor is on the IX basis.
 - GSC replicate of the Exos Z2S s64 car (110.55 @ 211.28).
 - The result json's metadata says precision fp8 / spec_decoding none. These are recipe defaults, the same as on the posted FP4 B1 point. The labels above come from the served config.
```

```text
FP4 (decode) | draft exclusion by source + attach-range evidence; no explicit line
q38-1p1d-curve-1125 + j-c3a81364-e354-4173-a37e (B5, Z2SG z48, q38-b5c-z2sg-c48s16-h224-fp4-gsc): 88.65 Mtok/$ @ x 223.32, TTFT p90 2.05 s, D2 0.0560. Untag: none.
Config: as z64 but c48 (1P1D GSC 8 chips; q38fxp both legs; Z2 paired KV; FP4 routed experts on decode only; 16 seats).
KV layout: Z2 paired KV (QWEN4_EXP_PACK_MAIN_KV=1). IX rules are silent on KV layout; PACK_MAIN_KV is a pure FP8 layout change (refuses non-FP8 main KV, excludes the MTP draft layers; pool_layout.py l.233-249 at d588b04a28); stored-bytes identity proven on CPU (PKVB j-d64c6c3e, 7/7 rows, 8/8 mutants); byte identity under TPU Mosaic compilation not separately proven; accuracy gates v3 PASS on the TPU runs.
IX basis: thinking ON; golden synthetic AL 2.32 (decode MTP k3); prefill MTP drafter k1; canonical 3600 s, 10 warm-up per lane, 0 errors.
Gates: as z64 (gate v3 PASS OF RECORD on x56z3 + x48z3; LongBench-only by user decision 12-02; GSM = 12-01 Z2 GSM legs PASS of record; 2-sigma floor = 4-seat G1 FP8 X twin bar). The gate ran at c24; this point is at c48.
Gate disclosures (1)-(4): the same four as z64, verbatim.
Other caveats:
 - The same form at c48 on Exos (j-2d61e14a) read VOID-CONFIG (decode-clean FAIL: oom 16, Traceback 1, engine_dead 6 lines). This GSC car read decode-clean (Traceback 0, OOM 0).
 - NOWORSE fails, waived by the user's 11-30 gap-point ruling.
 - The point is below the B5 competitor points (113.27 @ 225.37; 112.33 @ 223.41; neither is IX basis).
 - It replicates the Exos s48 served number within 0.2 % (descriptive).
 - The result json's metadata says fp8 / none; these are recipe defaults.
```

### `j-d8f737a6` (HIX800 c14s2, Exos 1P1D c14, 32.54 @ 525.91): its own exact-form gate pair at 2 seats, and its post disclosures

Copied from its post packages `post_hixc14s2_1125_v6.sh` (package sha256 `c8399104`) and `post_hixc14s2_1118_v6.sh` (`6cf26e2a`).

- GSM8K gate leg (2 seats): PASS of record (B6HIX-CLIMB-44, 2026-12-05T11:50:55Z; reader v3 read twice, leg.txt md5 `a88400f5`; arms `j-26b4eba1` + gsm-b-i2 `j-5c7587f5`; pooled p_h 0.97877 vs bar 0.96225; TWOSIGMA NOT-WEAKER, z 0.522).
- LongBench gate leg (2 seats): PASS of record (B6HIX-CLIMB-46, 2026-12-05T14:52:36Z; verified by CURVEBR-49 at 14:53:05Z): reader v3b `c7gread_v3b.py` `4964b5bc` + `c7gread_leg_v3b.sh` `befa0897`, PR `76da11ea`; two reads byte-identical (md5 `6179bc5f`); arms lb-a-i4 `j-51efc814` + lb-b-i2 `j-59f36ce4`; p_h 0.65000 (0.66, 0.64) vs bar 0.52232; twin 0.66; z -0.149, NOT-WEAKER.
- Disclosed by the reader (unverified): the stack arms ran on Exos while the twin and bases ran on default, and there is no Exos-vs-default eval parity of record.
- D2 0.0837 of record (reader `j-94023480`; row in the D2 table). STAGE3 v2 PASS (S3MAX 0). SHMB=0 PASS in the bench window [02:38:00, 03:42:00) on the prefill and decode logs (all 54 SHMB lines are warm-up, the last at 02:33:16).
- Two seats run decode in the 16-row MK bucket (8 live rows padded to 16; 697,249 of 698,000 steps). 155 dropped requests, inside the ladder note's bar of 164. The IX readings on `HXS_LEAN_DRAFT` and `MK_L47_FOLD` are those of the posted s4 points; there is no new IX key.
- Post order (MAIN ruling 2026-12-05T12:07:29Z): c14s2 posts before c7s1l7h1. It sits 1.447 Mtok/$ below the chord from 57.69 @ 450.80 (`j-4f7cc33d`) to c7s1l7h1 14.69 @ 587.05, so the reverse order would read NOWORSE FAIL for c14s2; the final line is the same in both orders.

### `j-3a9ee439` (HIX800 c21s3, Exos 1P1D c21, 46.88 @ 485.84): its own exact-form gate pair at 3 seats, and its post disclosures

Copied from its post packages `post_hixc21s3a_1125_v5.sh` (package sha256 `f0780eaf`) and `post_hixc21s3a_1118_v5.sh` (`aa627c63`).

- GSM8K gate leg (3 seats): PASS of record (B6HIX-CLIMB-44, 2026-12-05T12:12:14Z; verified by CURVEBR-48 at 12:13:47Z): reader v3b read twice, leg.txt md5 `55df44b1`; pooled 0.97726 vs bar 0.96225; TWOSIGMA NOT-WEAKER, z 0.257.
- LongBench gate leg (3 seats): PASS of record (B6HIX-CLIMB-47, 2026-12-05T16:40:06Z; verified by CURVEBR-50 at 16:41:04Z): reader v3b `c7gread_v3b.py` `4964b5bc` + `c7gread_leg_v3b.sh` `befa0897`, pre-statement PR `3467ef01` (locked before data, branch b); two reads byte-identical (md5 `8ab5b9b3`); arms lb-a-i4 `j-014801f5` + lb-b-i3 `j-7e11e232`; p_h 0.625 vs bar 0.52232; twin 0.66; z -0.517, NOT-WEAKER; AL11 pooled 2.8481; 0 Tracebacks in all 4 logs.
- The earlier i3 leg (lb-a-i3 `j-7365f928` + lb-b-i3) read INCONCLUSIVE OF RECORD: one prefill teardown EngineDeadError came before the exit line in arm a. Under the pre-statement, the leg of record then became lb-a-i4 + lb-b-i3.
- Disclosed by the reader (unverified): the stack arms ran on Exos while the twin and bases ran on default, and there is no Exos-vs-default eval parity of record.
- D2 0.0820 of record (reader `j-94023480`; row in the D2 table). STAGE3 v2 PASS (S3MAX 0). SHMB=0 PASS in the bench window [03:43:00, 04:47:00) (window inferred from the decode stats lines).
- 231 dropped requests, inside the bar of 241. One teardown-only Traceback after the bench ended in the served run. The IX readings on `HXS_LEAN_DRAFT` and `MK_L47_FOLD` are those of the posted s4 points; there is no new IX key.
- c21s3 reads BEATS-VISUAL-EXTEND, NOWORSE PASS, G3 +0.000 in every post position; it posted after c14s2 and before c7s1l7h1.

### `j-4a869a05` (HIX800 c7s1l7h1, Exos 1P1D c7, 14.69 @ 587.05): its own exact-form gate pair at 1 seat, IX ruling, and its post disclosures

Copied from its post packages `post_hixc7s1l7h1b_1125_v5.sh` (package sha256 `70a01eca`) and `post_hixc7s1l7h1b_1118_v5.sh` (`83cf38bd`).

- GSM8K gate leg (1 seat): PASS of record (HIX800-34, 2026-12-05T14:29:44Z; verified by CURVEBR-49 at 14:30:15Z): reader v4 `c7gread_v4.py` `6c64cbc3` under note `052ecad1`; two reads md5 `fd729be4`; arms `j-94b4ce08` 0.978772 + `j-0bcd4144` 0.974223 (n 1319); p_h 0.97650 vs bar 0.96225; twin 0.97574; z 0.127, NOT-WEAKER.
- LongBench gate leg (1 seat): PASS of record (HIX800-34, 2026-12-05T15:08:35Z; verified by CURVEBR-50 at 15:09:14Z): same reader, pairing per addendum r2d `8d747f43`; two reads md5 `f92036aa`; arms lb-a-r2 `j-dfbdb6da` 0.600 + lb-b-r3 `j-4d694b04` 0.600 (n 100); p_h 0.600 vs bar 0.52232; twin 0.660; z -0.880, NOT-WEAKER.
- "H1 (MK_HIER=1) engagement is code-only, with no log line."
- "The stack arms ran on Exos while the twin and bases ran on default, and there is no Exos-vs-default eval parity of record (unverified)."
- IX (MAIN ruling 2026-12-05T11:47:00Z): `VLLM_TPU_MK_HIER`, `VLLM_TPU_HXS_AR0ST`, `TPU_TOKEN_BUCKET_EXTRA` and the MK buckets are IX-ADMISSIBLE. `MK_HIER=1` changes the order in which the 8-rank decode all-reduce combines partial sums: not bitwise identical, same precision; the accumulate dtype was not checked.
- 76 dropped requests, inside the bar of 87. The lever attribution against c7s1 is n = 1 per arm. STAGE3 v2 PASS (S3MAX 0) and SHMB PASS (0) are descriptive rows (its note predates both).
- Post order (MAIN ruling 2026-12-05T12:07:29Z): c7s1l7h1 posted after c14s2 and c21s3; c14s2 after c7s1l7h1 would have read NOWORSE FAIL.

### `j-adc077e5` (HIX800 c6s1l7h1, Exos 1P1D c6, 13.41 @ 597.22): its own exact-form gate pair at 1 seat, IX ruling, and its post disclosures

Copied from its post packages `post_c69_1125_v1.sh` (package sha256 `63a4a876`) and `post_c69_1118_v1.sh` (`b6c58931`).

- GSM8K gate leg (1 seat): PASS of record (HIX800-80, 2026-12-08T04:25:38Z): arms gsm-a rl2 `j-58d7ca0d` + gsm-b `j-ebe2277a`; reads r1 `j-d4bee354` and r2 `j-6a86f3b7` byte-identical; v5 PASS, twosigma NOT-WEAKER, z 0.389, p_h 0.97801 (bar 0.96225), rows PASS
- LongBench gate leg (1 seat): PASS of record (HIX800-80, 2026-12-08T04:47:01Z): arms lb-a rl1 `j-461a058f` + lb-b rl2 `j-ae48eb1d`; reads r1 `j-631136d9` and r2 `j-ec0942ed` byte-identical; v5 PASS, twosigma NOT-WEAKER, z -0.517, p_h 0.62500 (FAIL bar 0.52232), rows PASS
- IX: IX-ADMISSIBLE (IX lead readings relayed by MAIN, 2026-12-08T06:28:21Z and 06:33:22Z). (a) `VLLM_TPU_MK_HIER=1` is an equal-precision reorder of the 8-rank decode all-reduce against the shipped default hier=2 (identity class, with the exact-form GSM8K + LongBench pair above). Code at 494381f2c `_forms/hix`: hier=1 rounds to bf16 at `megakernel/comm.py` l.159, l.189-191 (pair sum added in f32, stored bf16) and `blocks/hc/block.py` l.227; the default hier=2 (`qwen38_segment_call.py` l.45 `DEFAULT_HIER: int = 2`) rounds at l.155-156, l.189-191 and l.200: three bf16 roundings in both modes. `VLLM_TPU_HXS_AR0ST=0` is inert under hier=1 (`comm.py` l.276 asserts hier 2). `TPU_TOKEN_BUCKET_EXTRA` 4:8 and MK buckets 4:8:16 are shape-only. (c) IX Check 10 (served code from the published image, not a `--map-dir` overlay) applies to an IX / SemiAnalysis SUBMISSION, not to internal dash points; like every posted point on this sheet, this point ran the image tag `vllm:dongruizi-qwen38-flash-hostfinal-f1161cd65` plus a `--map-dir` tree (`tree_494381f2c_pp`), so a submission needs the levers ported into the published image and an image-only re-run.
- "H1 (MK_HIER=1) engagement: no trace of the served job; the IX lead accepted (b) the region-traced decode bench `j-e6f5fe55` (recipe exos-infx-qwen38-flash-bench, arm R2) as engagement evidence: it reads ar_comm 180 calls/step next to hc_mix 90 calls (2 rounds per all-reduce = hier=1; hier=2 would be 270). Bench and served job share the image tag, the map-dir tree `tree_494381f2c_pp`, src hash 6516b80aad, `Q38_FORM=hix`, TP8 / DCP4 decode, byte-equal decode vLLM args and 199 of 200 decode env keys incl. `VLLM_TPU_MK_HIER=1`; the differences are `VLLM_TPU_LOG_STEP_BUCKETS` (2000 vs 32, log cadence) and the bench harness / arm keys (R2 adds `VLLM_TPU_MK_SCOPES=2` + trace flags; MK_SCOPES only wraps code in jax.named_scope annotations and does not change the comm path or the hier selection: `kernel.py` l.120-123, `blocks/hc/comm.py` l.52-63)."
- "VLLM_TPU_MK_HIER=1 changes the reduction order of the 8-rank decode all-reduce: non-bitwise at the same precision."
- "The gate arms ran on Exos and there is no Exos-vs-default eval parity of record (unverified)."
- "65 of 1428 requests were dropped (0 error drops); the VALID rows of record passed (HIX800-36, 2026-12-05T18:51:57Z)."

### `j-2cac7223` (FP4 B6, Exos 1P1D c28, 56.71 @ 425.82): erratum X16F-P1, decode `QWEN4_EXP_PACK_MAIN_KV` of the gate's base arms

Post-data disclosure, approved by the user 2026-12-01. The exact-form gate pair `q38_jxv3gx16f` of this point compared the FP4 stack (decode `QWEN4_EXP_PACK_MAIN_KV=0`) with reused R2128 base arms whose decode ran `QWEN4_EXP_PACK_MAIN_KV=1`; the prereg did not declare it. The gate verdict and the posted point are unchanged (main's ruling (A), 2026-12-01T17:15Z). The erratum of record is quoted verbatim below: `q38_jxv3gx16f_ERRATUM_PACK1_LOCKED.md`, sha256 `537e0b5c1ee94780ac72e1d6f96a98a4c806d76b13ff034d7599cffdf4d9eaf6` (lane copy scratch/b6hix/x16f/; VM lock /tmp/claude-q38/b6hix/x16f/locks/).

```text
# ERRATUM X16F-P1 to PREREG q38_jxv3gx16f (the FP4 decode exact-form cold 2-sigma gate pair; gates the posted FP4 B6 point j-2cac7223)

LOCKED 2026-12-01 (B6HIX-CLIMB-9, on main's order ~18:0xZ; same form as ERRATUM H-E2 of q38_jxv3gx28hx). This erratum is POST-DATA and
DISCLOSURE ONLY. It changes no threshold, bar, row literal, verdict order, verdict or post, and it edits no locked file (append-only; the
prereg's own lane folder is not written to). It does not touch the dash: any change to the live post's note is the user's call.

## What it amends
- Prereg q38_jxv3gx16f (Mac scratch/jxexos2/prereg42/q38_jxv3gx16f_prereg_LOCKED.md, sha256
  3a3a3f0f0501e4eb48dddaa0ab50eaec850a15d17ce717a30b9e4965c94fa532), section 2 arms table, the BASE REUSE CHECK and G-B: none of them
  declares the decode QWEN4_EXP_PACK_MAIN_KV value of the reused base arms versus the stack arms.

## Facts (M unless marked; M = read by B6HIX-CLIMB-9 2026-12-01 ~18:05-18:11Z)
- Base arms used (prereg s2 table + BASE REUSE CHECK): gsm base_a j-c6fd1a16-3bf5-4bdb-9f25 / base_b j-a86cd68f-cf54-44d3-ab25;
  lb base_a j-32625492-253c-4e49-82a1 / base_b j-278293f2-e124-4e00-99ba (gx16, 2026-11-26, default cluster, REUSED, none created);
  gate base params gsm 853c6424 / lb bfa91f3b; R2128 car arm params 85834b4b / render 91f2f036 (G-B).
- Base decode PACK = 1: gate base params 853c6424aff5cdd23ce5ba5ea717a5f0 and bfa91f3b01ed884158169f2fc4999e81 each carry
  DECODE_EXTRA_SERVER_ENV item QWEN4_EXP_PACK_MAIN_KV=1; gate base renders b818a94089b3f84db0479151206b4d57 (gsm) and
  da39a721561a0111ee27fffbe6add783 (lb) set container env QWEN4_EXP_PACK_MAIN_KV "1" on decode and "0" on prefill.
- Stack decode PACK = 0: stack params gsm 7f013d140dddb018480b3d09714aeae8 / lb 7ff835dab10da6076d3291735f18cfaf carry 0 PACK_MAIN_KV
  items (stack source kit5f x_c16 68fa320defed9a457c4c5b212c15e6bb: 0 items); stack renders d6368218f86a9ac4f1bbd45b132115f6 (gsm) and
  199af5ba66ca47c803cbc23b4ee1c366 (lb) set QWEN4_EXP_PACK_MAIN_KV "0" on decode and on prefill.
- TWOSIGMA reference = the G1 x16h X FP8 stack arms (gsm j-8fdb84d1-7841-41d7-bb14 / j-d7527f43-18a4-415f-a43b, lb
  j-3e5765a6-37d0-47db-aa95 / j-82444932-bfae-4d4a-a336): their stack renders 1341736aacd8f1f2ad7f8259e2a0624f (gsm) and
  fdd84a264a2998da0ea42ca865c44805 (lb) set QWEN4_EXP_PACK_MAIN_KV "0" on decode and on prefill. TWOSIGMA is therefore PACK-consistent.
- Method: every render and params block above was decoded IN MEMORY (md5-verified against its Q38RENDER BEGIN line; nothing written) with
  scratch/b5climb/z2c/gate/fix2/peek_pack_v1.py (sha256 42d8298bcbd57e3e..., Z2G-FIX-2) from the post-lock dry captures
  scratch/jxexos2/dry42/dry_gsm_postlock_20261130T035737Z.part_* / dry_lb_postlock_20261130T035806Z.part_* (x16f) and
  scratch/jxgate1/logs/dry_x16h_{gsm,lb}_postlock_20261129T1841{17,59}Z.part_* (G1). That the --run used these same renders follows
  from the prereg's run-mode staged-copy equality rule (C), not from a runtime row; the q38f form logs no PACK-state line (I).
- Finding first made by B5-CLIMB-11 (runs.md 2026-12-01T17:14:56Z) and tabulated by Z2G-FIX-2's PACK audit
  (scratch/b5climb/z2c/gate/fix1/PACK_AUDIT.md, row 4); the facts above were re-read independently from the captures.

## Verdict of record (unchanged)
- Q38JXV3GX16F_LEG gate=gsm ... verdict=PASS and gate=lb ... verdict=PASS (runs.md 2026-11-30T07:27:28Z; gsm judge j-cff48dac
  07:09:03Z: McNemar b10 c12 p0.8318, TWOSIGMA z +0.455; lb TWOSIGMA z +0.000). Posted on that basis: j-2cac7223 56.71 @ 425.82 on
  q38-1p1d-curve-1125 (2026-11-30T17:59:28Z) and q38-pd-ixc-frontier-1118 (2026-11-30T18:16:51Z).

## Ruling in force
- Main's ruling (A), runs.md 2026-12-01T17:15:11Z: decode PACK=1 is accepted as the disclosed R2128 record base form.

## Disclosure line (for the live point; main gives it to the user)
PACK disclosure (post-data, 2026-12-01) for the posted FP4 B6 1P1D point j-2cac7223 (56.71 @ 425.82, on q38-1p1d-curve-1125 and q38-pd-ixc-frontier-1118): its exact-form gate pair q38_jxv3gx16f (PASS on both legs, 2026-11-30) compared the FP4 stack, whose decode ran QWEN4_EXP_PACK_MAIN_KV=0 (stack renders d6368218 / 199af5ba), against the reused R2128 record base arms gsm j-c6fd1a16 / j-a86cd68f and lb j-32625492 / j-278293f2 (gate renders b818a940 / da39a721), whose decode ran QWEN4_EXP_PACK_MAIN_KV=1 (paired main-KV page layout; found by B5-CLIMB-11, 2026-12-01). This base-vs-stack delta was not declared in prereg 3a3a3f0f. The key changes only the KV page layout and is believed lossless, which is not proven bitwise (U). It affects only the McNemar comparison against the base; the TWOSIGMA reference (X FP8 G1 stack arms, renders 1341736a / fdd84a26) ran PACK=0 like the stack (M). Under main's ruling (A) of 2026-12-01T17:15Z, decode PACK=1 is accepted as the disclosed R2128 base form; the gate verdict and the posted point are unchanged.
```

## VPS verify disclosure (main ruling 2026-12-05T06:15:09Z)

Each hix point that cites its VPS fallback counter carries this wording (300 for 1-seat points, 340 for 2-4-seat points).
Basis: HIX800-31 code read (reports/runs.md 2026-12-05T06:14:54Z): the counter is cumulative and counts live decode chunks; all
flagged rows accrue in the first 200 or fewer live chunks (bench warm-up) and the counter is flat over the measured window. A
positive-control CPU job that proves the counter would register a live flag is being built.

| Point | Disclosure | Read |
|---|---|---|
| hix c28s4 `j-4f7cc33d` (posted) | VPS uncovered 0 = no live row flagged after warm-up (counter flat at warm-up value 340). | B6HIX-CLIMB-42, 2026-12-05T06:11Z: all 8 ranks `chunks=708200 flagged_rows=340 covered_rows=340 uncovered_rows=0 max_rows=8` |
| HIX800 c14s2 `j-d8f737a6` (posted) | VPS uncovered 0 = no live row flagged after warm-up (counter flat at warm-up value 340). | CURVEBR-50, 2026-12-05 15:01Z (M): 27,976 `VPS_FALLBACK` counter lines over all 8 workers of the decode log (`vllm-pd.log`, md5 of the gz `bc240318`), every one `flagged_rows=340 covered_rows=340 uncovered_rows=0`; final on all 8 `chunks=699400 flagged_rows=340 covered_rows=340 uncovered_rows=0 max_rows=8` |
| HIX800 c21s3 `j-3a9ee439` (posted) | VPS uncovered 0 = no live row flagged after warm-up (counter flat at warm-up value 340). | CURVEBR-50, 2026-12-05 16:48Z (M): 28,600 `VPS_FALLBACK` counter lines over all 8 workers of the decode log (`vllm-pd.log`, md5 of the gz `ff915d47`), every one `flagged_rows=340 covered_rows=340 uncovered_rows=0`; final on all 8 `chunks=715000 flagged_rows=340 covered_rows=340 uncovered_rows=0 max_rows=8` |
| HIX800 c7s1l7h1 `j-4a869a05` (posted) | VPS uncovered 0 = no live row flagged after warm-up (counter flat at warm-up value 340; 300 was expected for 1 seat, cause of 340 unknown). | HIX800-33 / CURVEBR-47, 2026-12-05 ~10:2xZ (M): `uncovered_rows=0` on all 23,688 `VPS_FALLBACK` lines; `flagged_rows` flat at 340 through the bench window |
| HIX800 c6s1l7h1 `j-adc077e5` (posted) | `VLLM_TPU_VPS_PACK_GATHER` absent from the create command (count 0). VPS uncovered-row reading: VPS fallback reading PASS (FULL 22536 lines, unparsed 0, max uncovered_rows 0; KA c7 23688 exact; mutant caught; reader `j-8f7c95a0`) | HIX800-72, 2026-12-07T19:34:48Z (M); CURVEBR-69 re-read 2026-12-08 (M) |

## How to re-run a point

1. **Tree.** Check out this branch and map its `vllm-torchtpu` tree into every leg (`--map-dir <tree>:prefill:...` and decode), as the
   point's own job did.
2. **Recipe and params.** Rows marked "REPRODUCE.md row ..." have a params file of record in `q38_bands/params/` and a row in
   `q38_bands/merge_1124/REPRODUCE.md` (recipe `infx-qwen38-flash-agentx-disagg` or its Exos sibling, bundled in `q38_bands/recipe_root/`).
   **Old oxpd points: use `Q38_FORM=w3` where that file says `Q38_OXPD_FORM=1`** (on this branch `Q38_OXPD_FORM=1` runs Jiaxin's oxpd).
   Rows marked "stored render" re-run from the job's own render (`gs://cloud-devkit/jobs/<job>/recipe.yaml`, or `cdk job recipe <job>`):
   same recipe, same params, the map-dir pointed at this branch, and the selector in the "Re-run here with" column on every container.
3. **Exos rows** also need `Q38X_EXPECT_SRC_HASH` set to this tree's SRC (`find src -type f -name '*.py' -print0 | LC_ALL=C sort -z |
   xargs -0 sha1sum | sha1sum | cut -c1-10`), and see the Exos caveat in REPRODUCE.md step 3 (the Exos bootstrap patches the main
   package, not `_forms/<form>`).
   - `q38fx` already carries the Exos pre-patch in its bytes, so the Exos FP4 points re-run on it with `Q38_FORM=q38fx`.
   - `hixs` carries the same pre-patch for the hix form, so the hix c28s4 point re-runs on it with `Q38_FORM=hixs` on both
     legs. `q38fxe` is the Exos-patched form for fix E on the X path.
   - **Gap: the w3 Exos rows** (`j-8f66f71f`, `j-c325b23f`, `j-ebb63496`, `j-15ca9825`, `j-a8bff01e`). These ran the `2bc75911f5`
     main package with the Exos bootstrap patching that main package at run time. Under `Q38_FORM=w3` the bootstrap still patches the
     main package, not `_forms/w3`, so an Exos re-run of these rows needs an Exos-patched frozen form (as `q38fx` is for `q38f`).
     That form is owed. The "exact" in their rows is for the package bytes before the Exos patch.
4. **Basis.** Every posted point here runs thinking ON, a k1 prefill drafter and golden AL (IX basis). Keep it.
5. **Shared files every point runs** (`curve_postcheck.py` check (d) compares them by blob).
   - `src/sitecustomize.py` here is `b4aefd63a0`. Points from the older trees (`9f0c924d16`, `139d15a14e`, `2bc75911f5`, `1ea5a165a7`,
     `859e11f16e`) ran `2ba2df762a`. The only difference is an env-gated `CDK_MEMLOG` diagnostics block (66 added lines, nothing
     removed; it returns at once unless `CDK_MEMLOG=1`), so keep `CDK_MEMLOG` unset when re-running those points.
   - The gate `src/vllm_torchtpu/__init__.py` differs from the gate in each point's own tree only in the accepted-names list and the
     docstring (identical routing code, checked by AST). The exceptions are the pre-forms and oxpd gates of the re-keyed rows
     (`k_pkg`, `w3`, `oxk`): those points re-run through `Q38_FORM`, and the routing on this tree is proven by M1124 leg B.
   - The default proxy `examples/disagg/toy_proxy_server.py` is Jiaxin's (`304fc5bd16`). Older points re-run their own proxy through
     `Q38_PROXY_FORM`, as their rows say.

## How to add a lever (every new car and lever lands on this branch)

1. **Commit on top of this branch**, never a side branch: put the change in the living form the point uses (`b1`, `b3`, `d1121`,
   `hix` or `q38f`), behind a new env key that defaults off, and add the key to that form's compile-cache key when it changes a program.
   Never edit a frozen form (`k_*`, `oxk`, `w3`, `b1f`, `b3f`, `q38fpk`, `q38fx`, `b1h0`, `b3fa`, `q38fh1`, `hixf`, `q38fxp`, `q38fxe`, `b3fe`, `hixs`, `b3e`, `q38fxpg`) or Jiaxin's main package / `_forms/oxpd` in a q38
   lever commit.
2. **CPU proof before any car:** key unset == the parent commit (compile factors, the touched kernels' jaxpr at the served shapes,
   the form's tests), key set == the intended change, planted mutants caught; plus the M1124 kit with the living form's FORMHASH
   re-pinned. Pre-state it in runs.md.
3. **Then the car**, from this branch's tree. A point that is posted gets a row in this file in the same push.

## Proofs of record for this tree

- Head proved: `937074d386` (M5 = `af05b50fa8` M4 + frozen forms `q38fpk` / `q38fx`; SRC `dd0b78ba58`). The pushed merge
  commit `3551a72836` joined the previous head of this branch with M5 and added only `CURVE_POINTS.md`; this file's commit
  changes only `CURVE_POINTS.md` on top of it, so `src/` equals M5's.
- Stack on top of that head: the freeze commit (this file's commit; it adds `b1h0` / `b3fa` / `q38fh1` / `hixf`, the same tree ids
  as M5's living forms, and their four gate names), then the lever commits FU1 (the `q38f` compile-cache key covers the FP4MK /
  PAIRKV custom-op modules and `QWEN4_EXP_PACK_MAIN_KV`) and STARTUP-1 (startup levers in the living `b1` / `b3` / `hix` / `q38f`,
  env-keyed and default off, plus their tests). Their joint CPU proofs of record, on this stack:
  - PS-A v2 `q38-cpu-cb8-psa-stk-m1124` = `j-6295aec5-7868-49b6-8755`: the M1124 kit v6s + p1x v5 on the stacked head `d588b04a28` (F rows
    33 / 33 incl. the frozen names, gate tests 52 counted on pytest ids, living-form pins, planted form-byte mutants caught, the
    parse mutant CPM caught). Pass lines `CBP1X VERDICT PASS (F 33/33; ...)` and
    `M1124_SUMMARY PASS head d588b04a28 src ae422209a8 base 54e26bac92 points 23`.
    PS-A v1 `q38-cpu-cb7-psa-stk-m1124` = `j-e30b0d3e-4a6d-4fa4-b472` is a FAIL of record: every content check passed, but its control
    MFXPC wanted the `q38fx` refusal text inside the `q38fx` init-row log, and those rows fail earlier (`q38fx` has no
    `StagedConsumer._paired`), so the gate-test legs never ran. v2 changed only that control (p1x v4 -> v5).
  - PS-B `q38-cpu-cb7-psb-s1fu1p` = `j-d7761b36-eb20-41f0-8ab9`: the merged `q38f` `tpu_compiler.py` (`00cb6e1632` = STARTUP-1's
    `d294220016` + exactly FU1's hunk): FU1P rows 6 / 6 and mutants 5 / 5 on it, and the STARTUP-1 DEV-0 kit (P0 K1 K2 I T M)
    on C2 `cb9e5fe4c9` vs FU1-on-freeze `2844b14537`. Pass line
    `PSB SUMMARY PASS fu1p=PASS s1=PASS head cb9e5fe4c9 src 1b796340f0 base 2844b14537 src dbd12d62a7`.
  - MB8 is parked and is not on this branch.
- On top of STARTUP-1: PRECKEY-LOG (log-only path lines for the decode precision keys, 2 files of the living `q38f`; proof of
  record: the PKLOG CPU job `j-ef857526-5a72-4f1b-8667` PASS, 6 / 6 legs, on its own commit `84fee9ba50`, whose parent is the
  pushed PD head; the stack carries the same 2 blobs). Then the `q38fxp` commit (the form dir, its gate name and gate test; no living form changes). Its proof is
  PS-A above: the M1124 form row and FORMHASH pin for `q38fxp`, the planted-byte mutant MFXP caught, and the FXP PAIRKV rows
  12 / 12 under `q38fxp`, and the controls: the same init rows fail under `q38fx` (v2a), and a direct probe shows `q38fx`
  refusing `QWEN4_EXP_PACK_MAIN_KV=1` while `q38fxp` does not (v2b).
- Fix E (push 2) on this stack: PESTK `q38-cpu-cb8-pestk-e` = `j-74f47fbd-1fe6-4a6b-98bc` PASS of record (flag-off identity
  and regression on the E commit). Pass line `PESTK SUMMARY PASS rows=17/17 t5=59(compressed 3, gdn 36, main 7, ple 1, ring 12)
  base=ok flagoff=12/12 mut=15/15 regfail=0`. The proofs on the series before it are named in the E commit message (P-E0
  `j-fa9db7b2`, P-E1 `j-d61cde54`, P-E1d v2 `j-f4e5108c`, P-E1b `j-64230989`).
- Served evidence for fix E (a DEV decision, never a post): DKVE-7's DEV-E-F0 GSC pair (train T38h; E on vs E off; b3
  producer, q38f decode, 1P4D c176), verdict E PASS (partial: one E-on row is U), accepted by main on 2026-12-01 at 10:45Z
  as the DEV-E-F0 decision of record. D2 per decode: E on 0.00013 / 0.00015 / 0.00000 / 0.00281; E off 0.19651 / 0.34341 /
  0.19650 / 0.18652. The pair ran tree `f3541203bb` (P-E1). Its decode form `q38f` carries push 2's 4 fix E consumer files
  byte for byte (P-E2 in push 3 then changes 2 of them, `pd_connector.py` and `pd_staging.py`, in the living `q38f`).
  Its producer form `b3` (git tree `a181021676`) is `b3fa` + P-E1's 11 fix E files: the same 11 blobs
  that `b3fe` carries on the `b3f` base. The living `b3` here differs from it at 4 fix E paths (P-E1b). So the pair is served
  evidence for the consumer half and for P-E1's producer files; it is not evidence for the living `b3`'s P-E1b producer.
  Source: reports/runs.md, DKVE-7 2026-12-01T10:43:36Z and LEAD 10:44:54Z / 10:45:05Z.
- Landing chain (push 3): one CPU proof row per level, each run on that level's tree (PD / 1P1D commits; the two differ only
  in this file).
  - J1 MKGLUE, code + tests (`fb5140b727` / `4e621cddb5`): `q38-cpu-cb10-j1-mkglue` = `j-b62b7820-8441-40b5-af64`, the MKGLUE
    record kit (record `j-ca62824a`) re-pinned onto the chain, head vs the fix E tree. Pass line
    `MKGLUE P1A PR1 SUMMARY PASS mode record head fb5140b727 src 12a683efd2 legs 9 pass 9`.
  - J2 fix E on `b1` (`42d5fd04c0` / `8590f44493`): `q38-cpu-cb10-j2-b1e` = `j-1dacb0e5-6c7e-4098-aff6`, the P-E3 v2 kit (record
    `j-b62cb82b`) re-pinned, plus an identity leg against the pre-E `b1`. Pass line
    `CB10J2 SUMMARY PASS rows=12/12 base=ok flagoff=8/8 mut=6/6 ident0=3/3 regfail=0`.
  - J3 FDAS (`5f2929c695` / `cfd821fce3`) and TIER-X2 (`f8f56433be` / `c6b47e6ade`): `q38-cpu-cb10-j3-fdasx2` =
    `j-800e0cd1-aa3c-4be9-af5b`, the FDAS kit (record `j-80d29f5a`) and the X2P1 v2 kit (record `j-9ede1127`) on the TIER-X2
    level. Pass line `CB10J3 SUMMARY PASS fdas=ok x2=ok`.
  - J4 P-E2 (`3a66c07c05` / `f05fe4b44f`) and `q38fxe` (`cb3f72048e` / `8688d29fe3`): `q38-cpu-cb9-j4-pe2fxe` =
    `j-07c0f923-f36e-4bf9-bf61`. Pass line `CB9J4 SUMMARY PASS rowsF=10/10 baseF=ok flagoffF=6/6 mutF=5/5 rowsX=10/10 baseX=ok
    flagoffX=6/6 mutX=5/5 ident=5/5 gate=ok regfail=0`. Flag-off identity covers the suites it ran; the Exos patches ran on
    CPU only.
  - J5 `b3fe` (`c11d19f772` / `0caa64a69a`): `q38-cpu-cb10-j5-b3fe` = `j-c0aacb7c-7f94-4f04-a52b`, P-E4's kit (record `j-35f2a67f`)
    re-pinned to `_forms/b3fe`. Pass line
    `CB10J5 SUMMARY PASS rows=8/8 basef=ok basep=ok flagoff=4/4 mut=5/5 ident=9/9 gate=ok regfail=0`.
  - J6 `hixs` (`48c4c0344d` / `44a06264b7`): `q38-cpu-cb10-j6-hixs` = `j-2c187f4c-a276-4617-841d`. Its stage copied the served
    `_forms/hix` of the pre-patched tree into the proof tree as `_forms/hixs` after checking it against git `aab7812c37` by
    blob id; the job then checked the form identity, 7 / 7 imports and the gate test. Pass line
    `CB10J6 SUMMARY PASS r0=ok formid=ok import=7/7 gate=ok`.
- CDEFER level (push 4): one CPU proof row on that level's tree (PD `03cec0f1e1` / 1P1D `5d3bb1987b`, SRC `28585a1873`; the two
  differ only in this file).
  - J7 CDEFER: `q38-cpu-cb12-j7-cdefer` = `j-d8be2366-8ed8-4e5b-a4f3`, the CDEFER kit (record `j-fc06f622`, on `d2e4a0ee78`)
    re-pinned onto this level: the candidate and reader files are read from the staged tree (git blob ids checked), both commit
    pairs are checked, and the draft-window scan also covers the FDAS files `mtp_fused_loop.py` and `mtp.py` (one more mutant).
    Its static scan (by attribute name) found no read of the state the deferred wait writes, in the window, in `eagle3.py` or in
    the FDAS files. Pass line
    `CB12J7 SUMMARY PASS rows=10/10 mutants=6/6 head 03cec0f1e1 src 28585a1873`.
- L3-b level (push 5): one CPU proof row on that level's tree (PD `573d961684` / 1P1D `b6e3b9dc7d`, SRC `06ed0a3854`; the two
  differ only in this file).
  - J8 L3-b: `q38-cpu-cb12-j8-l3b` = `j-d42f73c4-d84f-464c-af61`, run on this level's tree, so it exercised the merged
    `raiden_connector.py` (mutant MUNSETLEAK edits that file and was killed). Kit = CACHEHIT's l3b v3 kit (record
    `j-fea140b9`) re-pinned onto this level's tree: only the tree pins moved (head SRC `06ed0a3854`, base SRC `28585a1873` = the
    CDEFER level); rows ROUNDTRIP, HIT, PD, REFUSE, UNSET, DRAFT, AGE, 9 mutants and 10 regression suites (head vs base) are the
    record kit's. Pass line `L3B SUMMARY PASS rows=12/12 base=13/13 mutants=9/9 regfail=0`, after the detail line
    `L3B DETAIL R0=ok head=06ed0a3854 base=28585a1873 ROWS=12/12 BASE=13/13 MUT=9/9 REG pass ... fail 0 of 10 ...`.
- Re-base merge (push 6): one CPU proof job on the merged PD tree `e9bcf04da1` (SRC `1dd527df6f`; the 1P1D merge differs only in
  this file): `q38-cpu-cb15-j9b-m6` = `j-6dbcc578-a4fb-46d1-bd04` (J9b). Its tree is the one J9 staged (the VM rebuilt the PD merge commit from our pushed
  PD head and matched its id). The 1P1D merge was rebuilt on the X16F head `9661ad4640` after the proof; its tree differs from the
  proven PD tree only in CURVE_POINTS.md. The first run, J9 `j-ee7cd47b-27bc-4bae-ab84`, passed legs (c1), (c2), (b1), (b2) and failed only in leg (a)'s
  PAIRKV rows: Jiaxin's `tests/` scaffolding moved to his new layout (his `tests/conftest.py` fixture reads an `ep_mesh` attribute the form
  packages do not have; his helper modules import his new module paths), so our form-run rows could not load. J9b runs those rows with our
  previous head's six scaffolding files overlaid in the proof's scratch copy only (`tests/conftest.py`, `test_tpu_connector.py`,
  `test_qwen4_exp_mtp.py`, `test_qwen4_exp_pool.py`, `test_qwen4_exp_offload.py`, `test_qwen4_exp_parallel.py`; the scaffolding the record
  run used), and the same rows without the overlay must fail, which they do. On this branch, tests_oxpd's PD prefix-cache tests do not run
  under Q38_FORM, because Jiaxin's tests/ helpers moved to the new layout. Five legs, each a record kit re-pinned onto this tree, run one at
  a time:
  - (a) the M1124 kit of PS-A v2 (record `j-6295aec5`) against base `aa13fba072`: 38 F rows (incl. `hixs`, `b3fe`, `q38fxe`), gate tests
    58, living-form pins, form-byte mutants, the parse mutant CPM, the PAIRKV rows 12/12 (overlay) with the no-overlay control failing. Pass line
    `M1124_SUMMARY PASS head e9bcf04da1 src 1dd527df6f base aa13fba072 points 23`.
  - (c1) J7 CDEFER: `CB12J7 SUMMARY PASS rows=10/10 mutants=6/6 head 03cec0f1e1 src 1dd527df6f`.
  - (c2) J8 L3-b, head vs base (base SRC `e8e1cf6a28`): `L3B SUMMARY PASS rows=12/12 base=13/13 mutants=9/9 regfail=0`.
  - (b1) P3a-v2 (his main-package tests, merged vs his tip):
    `CBP3A1130V2_SUMMARY PASS cmp=PASS precoll=1 mutA=1/1 mutC=1/1 parsemut=1/1 head e9bcf04da1 base aa13fba072 src 1dd527df6f`.
  - (b2) P3b-v2a (oxpd form tests and a per-form register smoke, merged vs our previous head; `test_wholestep.py` is not in it, a
    disclosed gap as in the first re-base proof):
    `CBP3B1130V2A_SUMMARY PASS cmp=PASS mutB=1/1 fsmoke=PASS 24/24 head e9bcf04da1 pushed 981a94f222 base aa13fba072 src 1dd527df6f`.
  Served evidence on the same base bytes: V-A `q38-m1130va-c212-h0-gsc` = `j-c76f1bd4-c6d7-4e41-9f91`, PASS of record on the first
  re-base tree `3829be53cb`; this tree equals it outside the paths our pushes changed since `281d1c4ee2`.
- P1b (M5): the M1124 kit v5p on `937074d386`: 24 F rows (the 12 form-keyed posted points incl. `j-2cac7223` on `q38fx`, and the
  in-flight legs above), gate tests (42), living-form pins and 5 planted form-byte mutants. CPU job `q38-cpu-cb3-m1124v5p-dev1`
  = `j-53ebc480-5216-4e21-a10e`; its pass line is `M1124_SUMMARY PASS head 937074d386 src dd0b78ba58 base 54e26bac92 points 23`.
- P1 and P3 below are about M4 `af05b50fa8` (P3 with the disclosed `test_wholestep.py` gap), which M5 extends only by
  the two new form dirs and two gate names.
- P1: the M1124 kit v5o on `af05b50fa8`: every M1124 point via its form key, F rows (both curve sheets) for the 12 form-keyed points (`k_pkg`, `w3`,
  `oxk`) and the 9 `b1f` / `b3f` points, living-form pins, gate tests and 3 planted form-byte mutants. CPU job
  `q38-cpu-cb1-m1124v5o-dev1` = `j-66fe38aa-ee51-4f9a-b0d1`; its pass line is
  `M1124_SUMMARY PASS head af05b50fa8 src d6f8388f4b base 54e26bac92 points 23`.
- P3: Jiaxin's 26 changed test files on this tree vs on `54e26bac92`, as CPU jobs that each need equal per-test outcomes on
  both trees and a planted mutant caught.
  - P3a (his 14 main-package test files + mutant MA): `q38-cpu-cb4-p3a-m4` = `j-a1daa50b-0a20-456b-ac6f` PASSED:
    `CBP3A_SUMMARY PASS cmp=PASS mutA=1/1 head af05b50fa8 base 54e26bac92 src d6f8388f4b` (383 PASSED / 3 FAILED on both trees,
    identical over 386 ids; the 3 failures are pre-existing on Jiaxin's tip).
  - P3b (his 12 `tests_oxpd` files under `Q38_OXPD_FORM=1`, one pytest per file per tree, 1800 s each + mutant MB):
    `q38-cpu-cb4-p3b-m4` = `j-cfe663dc-bfa9-4b0e-9476` FAILED of record by timeout
    (`CBP3B_SUMMARY FAIL cmp=FAIL mutB=1/1 head af05b50fa8 base 54e26bac92 src d6f8388f4b`). 11 of the 12 files had identical
    per-test outcomes on both trees (96 PASSED on this tree; 2 pre-existing failures in `test_mk_gdn_vec_rec.py`), and MB was
    caught. `test_wholestep.py` was killed at 1800 s on both trees with 10 PASSED each, identical. The oxpd form tree
    `e065b7fd65` is byte-identical on both trees.
  - `test_wholestep.py` in full = P3c + P3d (the earlier gap is closed). P3c (that file alone, one pytest per test function
    per tree, 3600 s each, + mutant MC) ran as `q38-cpu-cb4-p3c-m4` = `j-63ea027d-54bb-4156-bf6d` and `q38-cpu-cb4-p3c-base` =
    `j-2a6e591b-6421-419b-bc87`. Verdict of record: **NOT PROVEN** (`CBP3C_SUMMARY FAIL cmp=FAIL`). What it measured:
    - 35 of the 37 test functions finished on both trees. 34 of them gave identical outcomes.
    - 2 functions (`test_l1d08s1_identity`, `test_l2uapipe_identity`) did not finish within 3600 s on either tree; their
      parameter cases that did finish passed on both.
    - `test_union_attention_matches_per_row` passes here and fails on `54e26bac92`. The failure is a `TypeError` in the test's
      own negative-control stub (`broken()` gets an unexpected `t1=` keyword), and this branch carries the one-line test fix
      `269ecb3d7b` (the stub takes `**kw`). The file differs from Jiaxin's by that line only.
    - Mutant MC (a planted import error in `qsa_full.py`) was killed on this branch.
  - P3d closed it: only those 3 functions' 19 test ids (the 10 + 8 parameter cases of the two long functions and
    `test_union_attention_matches_per_row`), one pytest per test id, per-function limits 12600 / 5400 / 3600 s, + mutant MC:
    `q38-cpu-cb7-p3d-m4` = `j-e8613e6d-69fd-4493-bcda` and `q38-cpu-cb7-p3d-base` = `j-5410d8bb-e909-4808-a70b`. Every id finished on both trees
    with identical outcomes, except the declared delta (the stub `TypeError` above, our fix `269ecb3d7b`); MC was killed.
    Verdict line: `CBP3D_SUMMARY PASS cmp=PASS mutC=1/1 delta=declared ids=19 head af05b50fa8 base 54e26bac92 src d6f8388f4b`.
  - Two earlier single-job runs are not proofs: `j-9c7424b0` (kit defect: the `tests_oxpd` group never collected) and
    `j-e1ce0c6f` (that group was killed by its 4200 s timeout on both trees, so its outcomes were never compared).
- `b1h0` (`j-c275c999`) and `b3fa` (`j-b157161f`) are exact by tree id against `b7261403bd`'s `b1` / `b3`; `j-2cac7223` is exact on `q38fx`
  (P1b F row).
- Read results (exit codes, last lines, log md5s): reports/runs.md under CURVEBR-2, CURVEBR-3, CURVEBR-4, CURVEBR-5, CURVEBR-6, CURVEBR-7, CURVEBR-8, CURVEBR-9, CURVEBR-10 and CURVEBR-11.
