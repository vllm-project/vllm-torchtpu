# CURVE_POINTS: `shriharim/q38-pd-curve` (sheet `q38-pd-ixc-frontier-1118`)

This branch is the one tree for the team hand-off of this curve. Every posted point of the sheet re-runs from it, each through a
form key (`Q38_FORM`). Points that need no form key on their own tree get one here. The table says, per point, which code the
point ran, which form key re-runs it here, and whether that form's code is byte-identical (by git tree id) or covered by a proof.

## What the branch is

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
- Fact worth knowing: Jiaxin's `_forms/oxpd/vllm_torchtpu` (tree `e065b7fd65`) is byte-identical to our `q38f` package at `7af8e6ca0b`
  (shagarw's q38f-1124-opt). His PD-proposal decode form is the q38f code we serve, without our FP4MK / PAIRKV additions.

## How forms work

`src/vllm_torchtpu/__init__.py` reads `Q38_FORM` once at import. `Q38_FORM=<name>` points the package at
`src/vllm_torchtpu/_forms/<name>/vllm_torchtpu/` and nothing else from the main package runs. Unset runs the main package (Jiaxin's, with the two default-off P-AR384 files above);
`Q38_OXPD_FORM=1` runs `_forms/oxpd` (Jiaxin's). Frozen forms never change; living forms (`b1`, `b3`, `d1121`, `hix`, `q38f`) take new
levers env-keyed and default off.

## Posted points (22 jobs, membership as of 2026-11-30 19:15Z)

| Job | Point (Mtok/$ @ x, TTFT p90 s) | Topology, c, seats | Ran (tree, selector) | Re-run here with | Code equality | Recipe / params of record |
|---|---|---|---|---|---|---|
| `j-c275c999-8aa3-4c62-8a58` | 323.72 @ 98.28 (TTFT 5.47) | 1P1D c212, d128 k2 / p14, FP4 decode | b7261403bd, Q38_FORM=b1 | `Q38_FORM=b1` | exact: _forms/b1 == b7261403bd's (tree 37473cc677) | stored render |
| `j-0e5adfa9-c8bc-4a08-82fe` | 284.01 @ 123.77 (TTFT 7.01) | 1P1D c184, d64 k3 / p14 (C2 form) | 99b8276fa8, Q38_FORM=b1 | `Q38_FORM=b1f` | exact: _forms/b1f == 99b8276fa8's _forms/b1 (tree 8a51b239c5) | stored render |
| `j-23d6b74d-e32c-4529-b83d` | 278.46 @ 123.97 (TTFT 5.05) | 1P1D c176, d64 k3 / p14 (C2 form) | 99b8276fa8 (I: same tarball bytes as c184-f), Q38_FORM=b1 | `Q38_FORM=b1f` | exact (as c184-f) | stored render |
| `j-2cac7223-f494-44fe-9944` | 56.71 @ 425.82 (TTFT 8.97) | Exos 1P1D c28, d4 k3 / p8, FP4 decode | Exos tree `tree_475cf570b2_fp4mkasfix12`, Q38_FORM=q38f (that q38f = `3b578d14ad` + the 7 Exos `q38fpp1` pre-patched files) | `Q38_FORM=q38fx` | exact: _forms/q38fx (tree 8db034be2e) == that tree's _forms/q38f, file by file (blob ids measured on the VM) | stored render (Exos) |
| `j-44062d3f-7b32-42db-998e` | 238.17 @ 158.26 (TTFT 9.77) | 1P2D c224, d32 k3 / p14 | 99b8276fa8, Q38_FORM=b3 | `Q38_FORM=b3f` | exact: _forms/b3f == 99b8276fa8's _forms/b3 (tree 97d3b886fa) | stored render |
| `j-9c7a0e4c-698c-4b59-ab92` | 205.82 @ 167.23 (TTFT 3.19) | 1P2D c176, d32 / p14 | 99b8276fa8 (I), Q38_FORM=b3 | `Q38_FORM=b3f` | as j-44062d3f | stored render |
| `j-d2c09973-0e8a-4033-a84d` | 173.29 @ 193.13 (TTFT 3.24) | 1P3D c192, d32 / p14 | 99b8276fa8 (I), Q38_FORM=b3 | `Q38_FORM=b3f` | as j-44062d3f | stored render |
| `j-9d4d616e-2cf1-413f-80c8` | 185.05 @ 189.07 (TTFT 4.49) | 1P3D c208, d32 / p14 | 99b8276fa8 (I), Q38_FORM=b3 | `Q38_FORM=b3f` | as j-44062d3f | stored render |
| `j-4af87005-509c-4595-acbe` | 148.70 @ 209.99 (TTFT 5.06) | 1P4D c208, d32 / p14 | 99b8276fa8 (I), Q38_FORM=b3 | `Q38_FORM=b3f` | as j-44062d3f | stored render |
| `j-3525ed36-5089-4da7-ba22` | 139.42 @ 214.66 (TTFT 3.65) | 1P4D c192, d32 / p14 | 99b8276fa8 (I), Q38_FORM=b3 | `Q38_FORM=b3f` | as j-44062d3f | stored render |
| `j-57e28d43-07cf-4f1e-870b` | 217.25 @ 160.32 (TTFT 7.60) | 1P2D c200, d28 / p14 | 9f0c924d16 main package, no form key | `Q38_FORM=k_pkg Q38_PROXY_FORM=k Q38_STD=legacy` | exact: k_pkg package 28f4c88f40 == 9f0c924d16:src/vllm_torchtpu | REPRODUCE.md row B3/B4 c200spk |
| `j-06309a47-ab89-44ad-91e6` | 215.40 @ 162.06 (TTFT 5.40) | 1P2D c192, d32 / p14 | 9f0c924d16 main package | `Q38_FORM=k_pkg Q38_PROXY_FORM=k Q38_STD=legacy` | exact (as j-57e28d43) | REPRODUCE.md row B4 c192 T54f |
| `j-3e719845-9fe9-4de1-9039` | 228.72 @ 158.46 (TTFT 7.46) | 1P2D c208, d32 / p14 | 139d15a14e main package | `Q38_FORM=k_pkg Q38_PROXY_FORM=opener` | exact: k_pkg 28f4c88f40 == 139d15a14e:src/vllm_torchtpu | REPRODUCE.md row B3 c208 cache -i2 |
| `j-ae47c037-ffd6-4876-b7f1` | 219.00 @ 160.28 (TTFT 4.74) | 1P2D c192, d32 / p14 | 139d15a14e main package | `Q38_FORM=k_pkg Q38_PROXY_FORM=opener` | exact (as j-3e719845) | REPRODUCE.md row B4 c192 cache T51k |
| `j-8f66f71f-2e30-483f-b58c` | 117.62 @ 238.97 (TTFT 9.85) | Exos 1P2D c104, d12 / p8 | w3 2bc75911f5 main package, no form key | `Q38_FORM=w3 Q38_PROXY_FORM=w3` | exact: _forms/w3 package 69b1b47835 == 2bc75911f5:src/vllm_torchtpu | REPRODUCE.md row B5 Exos p2c104 (Add Q38_FORM=w3, not Q38_OXPD_FORM=1) |
| `j-c325b23f-5785-454b-bee8` | 109.61 @ 240.61 (TTFT 7.19) | Exos 1P2D c96, d12 / p8 | 2bc75911f5 main package | `Q38_FORM=w3 Q38_PROXY_FORM=w3` | exact (as j-8f66f71f) | REPRODUCE.md row B5 Exos p2c96 (Q38_FORM=w3) |
| `j-ebb63496-df01-4d7a-9e41` | 80.46 @ 276.22 (TTFT 2.29) | Exos 1P3D c88, d64 / p8 | 2bc75911f5 main package | `Q38_FORM=w3 Q38_PROXY_FORM=w3` | exact (as j-8f66f71f) | REPRODUCE.md row B6 Exos p3c88 (Q38_FORM=w3) |
| `j-15ca9825-0a7a-4943-b683` | 75.05 @ 288.67 (TTFT 2.21) | Exos 1P3D c80, d64 / p8 | 2bc75911f5 main package | `Q38_FORM=w3 Q38_PROXY_FORM=w3` | exact (as j-8f66f71f) | REPRODUCE.md row B6 Exos p3c80 (Q38_FORM=w3) |
| `j-a8bff01e-39c7-45d5-96a5` | 64.57 @ 321.27 (TTFT 5.11) | Exos 1P3D c72, d64 / p8 | 2bc75911f5 main package (I) | `Q38_FORM=w3 Q38_PROXY_FORM=w3` | exact (as j-8f66f71f) | REPRODUCE.md row B6 Exos p3c72 (Q38_FORM=w3) |
| `j-6b77f816-02bd-410c-bf57` | 62.64 @ 408.48 (TTFT 4.20) | 1P3D c66, d4 / p8 (HIX P1) | 1ea5a165a7 with Q38_OXPD_FORM=1 | `Q38_FORM=oxk Q38_PROXY_FORM=k Q38_STD=legacy, remove Q38_OXPD_FORM` | exact: oxk package 033a46e02a == 1ea5a165a7:_forms/oxpd/vllm_torchtpu | REPRODUCE.md row B6 HIX P1 p3c66m |
| `j-52573012-2db0-4287-971a` | 31.45 @ 437.66 (TTFT 1.45) | 1P4D c40, d3 / p8 (HIX-o) | 859e11f16e with Q38_OXPD_FORM=1 | `Q38_FORM=oxk Q38_PROXY_FORM=opener, remove Q38_OXPD_FORM` | exact: oxk 033a46e02a == 859e11f16e:_forms/oxpd/vllm_torchtpu | REPRODUCE.md row B6 HIX-o p4c40m |
| `j-64d5ef35-5b97-4125-8b6c` | 43.91 @ 426.27 (TTFT 2.55) | 1P4D c56, d3 / p8 (HIX-o) | 859e11f16e with Q38_OXPD_FORM=1 | `Q38_FORM=oxk Q38_PROXY_FORM=opener, remove Q38_OXPD_FORM` | exact (as j-52573012) | REPRODUCE.md row B6 HIX-o p4c56m r3 |

Correction (2026-11-30): an earlier draft of this file gave `j-2cac7223` the form `q38f` = `3b578d14ad` + PAIRKV. That missed the
7-file Exos pre-patch its tree carried, so no dir on the branch equalled what it ran until `q38fx` was added (commit M5). This
point was posted before the branch-first rule.

Labels: "exact" means the form dir (or package dir) on this branch has the same git tree id as the code the point ran. "(I)" marks a
tree inferred from identical tarball bytes and the same form key as a sibling whose tree is measured (CURVE-AUDIT-1 1.5).

## Points in flight (each posts only after `curve_postcheck.py` passes on the pushed head)

The proxy of every PD car below is tree `cc23d50903`. Its `toy_proxy_server.py` (blob `0532c97577`) is byte-identical to this
branch's `examples/disagg/_q38_proxy_forms/toy_proxy_server_opener.py`, so re-run with `Q38_PROXY_FORM=opener`.
"Served == git" below was measured on the VM (stage_cb3_m5_v2.sh): each served form dir has the same per-file git blob ids
as the dir named here.

Correction (2026-12-01): the previous revision of this file left `Q38_PROXY_FORM=opener` out of the re-run recipe of the
rows below whose proxy is tree `cc23d50903`. Without it, `toy_proxy_server.py` on this branch runs Jiaxin's default proxy
(`304fc5bd16`), not the proxy those cars ran. Each such row now names it.

| Car (job) | Prefill leg ran | Decode leg ran | Re-run here with | Code equality on this branch |
|---|---|---|---|---|
| car 1 T36x `q38-s8pk-p4d-c192s8` (`j-420f9399-7171-497c-9a23`) | `Q38_FORM=b3` at `5626375c76` (dir `97d3b886fa`) | `Q38_FORM=q38f` at `5626375c76` (dir `6057773e72`), `QWEN4_EXP_PACK_MAIN_KV=1` | prefill `Q38_FORM=b3f`, decode `Q38_FORM=q38fpk`, proxy `Q38_PROXY_FORM=opener` (same env otherwise) | exact: `b3f` == `97d3b886fa`, `q38fpk` == `6057773e72` |
| car 1b T37l `q38-s8pk-p4d-c208s8` (`j-1e2374fb-1961-42b6-a742`) | `Q38_FORM=b3` at `5626375c76` (dir `97d3b886fa`) | `Q38_FORM=q38f` at `5626375c76` (dir `6057773e72`), `QWEN4_EXP_PACK_MAIN_KV=1` | prefill `Q38_FORM=b3f`, decode `Q38_FORM=q38fpk`, proxy `Q38_PROXY_FORM=opener` (same env otherwise) | exact: `b3f` == `97d3b886fa`, `q38fpk` == `6057773e72` |
| car 3 T37j `q38-s4pk-p6d-c168s4` (`j-7fe3907d-f585-45bb-a3f5`) | `Q38_FORM=b3` at `5626375c76` (dir `97d3b886fa`) | `Q38_FORM=q38f` at `5626375c76` (dir `6057773e72`), `QWEN4_EXP_PACK_MAIN_KV=1` | prefill `Q38_FORM=b3f`, decode `Q38_FORM=q38fpk`, proxy `Q38_PROXY_FORM=opener` (same env otherwise) | exact: `b3f` == `97d3b886fa`, `q38fpk` == `6057773e72` |
| C1 `q38-b3pdfp4-2d192-r1` (`j-2a7af891-5c63-482d-ab60`) | `Q38_FORM=b3` at M3 `4f6d9fd52b` (dir `fb68add9e6`) | same form, `VLLM_TPU_FP4_DECODE_EXPERTS=1` | `Q38_FORM=b3`, proxy `Q38_PROXY_FORM=opener` | exact: `b3` == `fb68add9e6` |
| C2 `q38-b3pdfp4-3d192-r1` (`j-3e2d3d20-f94b-4425-8c82`) | `Q38_FORM=b3` at M3 `4f6d9fd52b` (dir `fb68add9e6`) | same form, `VLLM_TPU_FP4_DECODE_EXPERTS=1` | `Q38_FORM=b3`, proxy `Q38_PROXY_FORM=opener` | exact: `b3` == `fb68add9e6` |
| H1 `q38-pdhx-fp4f0-p6d-c168s4` (`j-9110d143-1620-4c05-810b`) | `Q38_FORM=b3` at `5626375c76` (dir `97d3b886fa`) | `Q38_FORM=q38f` = `5626375c76` + the 9 FP4MK files of `92dc54a842` | prefill `Q38_FORM=b3f`, decode `Q38_FORM=q38f`, proxy `Q38_PROXY_FORM=opener` | exact: `b3f`; decode == this branch's `q38f` `29fe8963e3` |
| T37w `q38-b3pds16-2d144-r1` (1P2D c144, 16 decode seats; filed, job id added when created) | `Q38_FORM=b3` at M3 `4f6d9fd52b` (dir `fb68add9e6`) | same form, `VLLM_TPU_FP4_DECODE_EXPERTS=1`, the C1 / C2 decode env with 16 seats and 48 extra token buckets (max-num-batched-tokens 128); car file of record sha256 `07a36ae0` | `Q38_FORM=b3`, proxy `Q38_PROXY_FORM=opener` | exact: `b3` == `fb68add9e6` |
| T37w `q38-b3pds16-2d136-r1` (1P2D c136, 16 decode seats; filed, job id added when created) | `Q38_FORM=b3` at M3 `4f6d9fd52b` (dir `fb68add9e6`) | as 2d144 at c136; car file of record sha256 `f67a9da9` | `Q38_FORM=b3`, proxy `Q38_PROXY_FORM=opener` | exact: `b3` == `fb68add9e6` |

Not a curve point: the MB8 microbench T37x `q38-mb8-wsb-dev` (`j-be1a56de-6d55-443e-8ef8`, Exos bench4, 4 chips, not for the dash)
ran tree `8171214140` = the earlier PD docs commit `c1a9b04fc4` (same `src/` as M4) + the MB8 commits, which are not on this
branch. MB8 lands here as a commit only if it is kept and its proofs pass.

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
   Never edit a frozen form (`k_*`, `oxk`, `w3`, `b1f`, `b3f`, `q38fpk`, `q38fx`) or Jiaxin's main package / `_forms/oxpd` in a q38
   lever commit.
2. **CPU proof before any car:** key unset == the parent commit (compile factors, the touched kernels' jaxpr at the served shapes,
   the form's tests), key set == the intended change, planted mutants caught; plus the M1124 kit with the living form's FORMHASH
   re-pinned. Pre-state it in runs.md.
3. **Then the car**, from this branch's tree. A point that is posted gets a row in this file in the same push.

## Proofs of record for this tree

- Head proved: `937074d386` (M5 = `af05b50fa8` M4 + frozen forms `q38fpk` / `q38fx`; SRC `dd0b78ba58`). The pushed merge
  commit `58d51f8563` joined the previous head of this branch with M5 and added only `CURVE_POINTS.md`; this file's commit
  changes only `CURVE_POINTS.md` on top of it, so `src/` equals M5's.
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
  - **Gap (disclosed): `test_wholestep.py` is not yet compared in full.** P3c (that file alone, one pytest per test function
    per tree, 3600 s each, + mutant MC) is pending; its job ids and result will be added in a later docs commit.
  - Two earlier single-job runs are not proofs: `j-9c7424b0` (kit defect: the `tests_oxpd` group never collected) and
    `j-e1ce0c6f` (that group was killed by its 4200 s timeout on both trees, so its outcomes were never compared).
- `b1` (`j-c275c999`) is exact by tree id against `b7261403bd`; `j-2cac7223` is exact on `q38fx` (P1b F row).
- Read results (exit codes, last lines, log md5s): reports/runs.md under CURVEBR-2, CURVEBR-3 and CURVEBR-4.
