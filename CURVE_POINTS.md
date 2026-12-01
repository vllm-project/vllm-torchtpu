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
- Fact worth knowing: Jiaxin's `_forms/oxpd/vllm_torchtpu` (tree `e065b7fd65`) is byte-identical to our `q38f` package at `7af8e6ca0b`
  (shagarw's q38f-1124-opt). His PD-proposal decode form is the q38f code we serve, without our FP4MK / PAIRKV additions.

## How forms work

`src/vllm_torchtpu/__init__.py` reads `Q38_FORM` once at import. `Q38_FORM=<name>` points the package at
`src/vllm_torchtpu/_forms/<name>/vllm_torchtpu/` and nothing else from the main package runs. Unset runs the main package (Jiaxin's, with the two default-off P-AR384 files above);
`Q38_OXPD_FORM=1` runs `_forms/oxpd` (Jiaxin's). Frozen forms never change; living forms (`b1`, `b3`, `d1121`, `hix`, `q38f`) take new
levers env-keyed and default off.

## Posted points (18 jobs, membership as of 2026-12-01 03:44Z: cars 1b / 1 / 3 posted, 7 dominated points untagged)

| Job | Point (Mtok/$ @ x, TTFT p90 s) | Topology, c, seats | Ran (tree, selector) | Re-run here with | Code equality | Recipe / params of record |
|---|---|---|---|---|---|---|
| `j-c275c999-8aa3-4c62-8a58` | 323.72 @ 98.28 (TTFT 5.47) | 1P1D c212, d128 k2 / p14, FP4 decode | b7261403bd, Q38_FORM=b1 | `Q38_FORM=b1h0` | exact: _forms/b1h0 == b7261403bd's _forms/b1 (tree 37473cc677) | stored render |
| `j-0e5adfa9-c8bc-4a08-82fe` | 284.01 @ 123.77 (TTFT 7.01) | 1P1D c184, d64 k3 / p14 (C2 form) | 99b8276fa8, Q38_FORM=b1 | `Q38_FORM=b1f` | exact: _forms/b1f == 99b8276fa8's _forms/b1 (tree 8a51b239c5) | stored render |
| `j-23d6b74d-e32c-4529-b83d` | 278.46 @ 123.97 (TTFT 5.05) | 1P1D c176, d64 k3 / p14 (C2 form) | 99b8276fa8 (I: same tarball bytes as c184-f), Q38_FORM=b1 | `Q38_FORM=b1f` | exact (as c184-f) | stored render |
| `j-2cac7223-f494-44fe-9944` | 56.71 @ 425.82 (TTFT 8.97) | Exos 1P1D c28, d4 k3 / p8, FP4 decode | Exos tree `tree_475cf570b2_fp4mkasfix12`, Q38_FORM=q38f (that q38f = `3b578d14ad` + the 7 Exos `q38fpp1` pre-patched files) | `Q38_FORM=q38fx` | exact: _forms/q38fx (tree 8db034be2e) == that tree's _forms/q38f, file by file (blob ids measured on the VM) | stored render (Exos) |
| `j-44062d3f-7b32-42db-998e` | 238.17 @ 158.26 (TTFT 9.77) | 1P2D c224, d32 k3 / p14 | 99b8276fa8, Q38_FORM=b3 | `Q38_FORM=b3f` | exact: _forms/b3f == 99b8276fa8's _forms/b3 (tree 97d3b886fa) | stored render |
| `j-9c7a0e4c-698c-4b59-ab92` | 205.82 @ 167.23 (TTFT 3.19) | 1P2D c176, d32 / p14 | 99b8276fa8 (I), Q38_FORM=b3 | `Q38_FORM=b3f` | as j-44062d3f | stored render |
| `j-d2c09973-0e8a-4033-a84d` | 173.29 @ 193.13 (TTFT 3.24) | 1P3D c192, d32 / p14 | 99b8276fa8 (I), Q38_FORM=b3 | `Q38_FORM=b3f` | as j-44062d3f | stored render |
| `j-9d4d616e-2cf1-413f-80c8` | 185.05 @ 189.07 (TTFT 4.49) | 1P3D c208, d32 / p14 | 99b8276fa8 (I), Q38_FORM=b3 | `Q38_FORM=b3f` | as j-44062d3f | stored render |
| `j-4af87005-509c-4595-acbe` | 148.70 @ 209.99 (TTFT 5.06) | 1P4D c208, d32 / p14 | 99b8276fa8 (I), Q38_FORM=b3 | `Q38_FORM=b3f` | as j-44062d3f | stored render |
| `j-57e28d43-07cf-4f1e-870b` | 217.25 @ 160.32 (TTFT 7.60) | 1P2D c200, d28 / p14 | 9f0c924d16 main package, no form key | `Q38_FORM=k_pkg Q38_PROXY_FORM=k Q38_STD=legacy` | exact: k_pkg package 28f4c88f40 == 9f0c924d16:src/vllm_torchtpu | REPRODUCE.md row B3/B4 c200spk |
| `j-06309a47-ab89-44ad-91e6` | 215.40 @ 162.06 (TTFT 5.40) | 1P2D c192, d32 / p14 | 9f0c924d16 main package | `Q38_FORM=k_pkg Q38_PROXY_FORM=k Q38_STD=legacy` | exact (as j-57e28d43) | REPRODUCE.md row B4 c192 T54f |
| `j-3e719845-9fe9-4de1-9039` | 228.72 @ 158.46 (TTFT 7.46) | 1P2D c208, d32 / p14 | 139d15a14e main package | `Q38_FORM=k_pkg Q38_PROXY_FORM=opener` | exact: k_pkg 28f4c88f40 == 139d15a14e:src/vllm_torchtpu | REPRODUCE.md row B3 c208 cache -i2 |
| `j-ae47c037-ffd6-4876-b7f1` | 219.00 @ 160.28 (TTFT 4.74) | 1P2D c192, d32 / p14 | 139d15a14e main package | `Q38_FORM=k_pkg Q38_PROXY_FORM=opener` | exact (as j-3e719845) | REPRODUCE.md row B4 c192 cache T51k |
| `j-52573012-2db0-4287-971a` | 31.45 @ 437.66 (TTFT 1.45) | 1P4D c40, d3 / p8 (HIX-o) | 859e11f16e with Q38_OXPD_FORM=1 | `Q38_FORM=oxk Q38_PROXY_FORM=opener, remove Q38_OXPD_FORM` | exact: oxk 033a46e02a == 859e11f16e:_forms/oxpd/vllm_torchtpu | REPRODUCE.md row B6 HIX-o p4c40m |
| `j-64d5ef35-5b97-4125-8b6c` | 43.91 @ 426.27 (TTFT 2.55) | 1P4D c56, d3 / p8 (HIX-o) | 859e11f16e with Q38_OXPD_FORM=1 | `Q38_FORM=oxk Q38_PROXY_FORM=opener, remove Q38_OXPD_FORM` | exact (as j-52573012) | REPRODUCE.md row B6 HIX-o p4c56m r3 |
| `j-1e2374fb-1961-42b6-a742` | 146.03 @ 319.03 (TTFT 9.18) | car 1b T37l `q38-s8pk-p4d-c208s8`: 1P4D c208, 8 decode seats | `5626375c76`: prefill Q38_FORM=b3, decode Q38_FORM=q38f + `QWEN4_EXP_PACK_MAIN_KV=1`, proxy tree `cc23d50903` | prefill `Q38_FORM=b3f`, decode `Q38_FORM=q38fpk`, proxy `Q38_PROXY_FORM=opener` (same env otherwise) | exact: `b3f` == `97d3b886fa`, `q38fpk` == `6057773e72`, opener == blob `0532c97577` | stored render |
| `j-420f9399-7171-497c-9a23` | 140.99 @ 322.78 (TTFT 6.67) | car 1 T36x `q38-s8pk-p4d-c192s8`: 1P4D c192, 8 decode seats | `5626375c76`: prefill Q38_FORM=b3, decode Q38_FORM=q38f + `QWEN4_EXP_PACK_MAIN_KV=1`, proxy tree `cc23d50903` | prefill `Q38_FORM=b3f`, decode `Q38_FORM=q38fpk`, proxy `Q38_PROXY_FORM=opener` (same env otherwise) | exact: `b3f` == `97d3b886fa`, `q38fpk` == `6057773e72`, opener == blob `0532c97577` | stored render |
| `j-7fe3907d-f585-45bb-a3f5` | 88.31 @ 413.46 (TTFT 6.52) | car 3 T37j `q38-s4pk-p6d-c168s4`: 1P6D c168, 4 decode seats | `5626375c76`: prefill Q38_FORM=b3, decode Q38_FORM=q38f + `QWEN4_EXP_PACK_MAIN_KV=1`, proxy tree `cc23d50903` | prefill `Q38_FORM=b3f`, decode `Q38_FORM=q38fpk`, proxy `Q38_PROXY_FORM=opener` (same env otherwise) | exact: `b3f` == `97d3b886fa`, `q38fpk` == `6057773e72`, opener == blob `0532c97577` | stored render |

## Formerly posted (untagged as dominated on 2026-12-01 03:40Z; they still re-run from this branch)

| Job | Point (Mtok/$ @ x, TTFT p90 s) | Topology, c, seats | Ran (tree, selector) | Re-run here with | Code equality | Recipe / params of record |
|---|---|---|---|---|---|---|
| `j-8f66f71f-2e30-483f-b58c` | 117.62 @ 238.97 (TTFT 9.85) | Exos 1P2D c104, d12 / p8 | w3 2bc75911f5 main package, no form key | `Q38_FORM=w3 Q38_PROXY_FORM=w3` | exact: _forms/w3 package 69b1b47835 == 2bc75911f5:src/vllm_torchtpu | REPRODUCE.md row B5 Exos p2c104 (Add Q38_FORM=w3, not Q38_OXPD_FORM=1) |
| `j-c325b23f-5785-454b-bee8` | 109.61 @ 240.61 (TTFT 7.19) | Exos 1P2D c96, d12 / p8 | 2bc75911f5 main package | `Q38_FORM=w3 Q38_PROXY_FORM=w3` | exact (as j-8f66f71f) | REPRODUCE.md row B5 Exos p2c96 (Q38_FORM=w3) |
| `j-ebb63496-df01-4d7a-9e41` | 80.46 @ 276.22 (TTFT 2.29) | Exos 1P3D c88, d64 / p8 | 2bc75911f5 main package | `Q38_FORM=w3 Q38_PROXY_FORM=w3` | exact (as j-8f66f71f) | REPRODUCE.md row B6 Exos p3c88 (Q38_FORM=w3) |
| `j-15ca9825-0a7a-4943-b683` | 75.05 @ 288.67 (TTFT 2.21) | Exos 1P3D c80, d64 / p8 | 2bc75911f5 main package | `Q38_FORM=w3 Q38_PROXY_FORM=w3` | exact (as j-8f66f71f) | REPRODUCE.md row B6 Exos p3c80 (Q38_FORM=w3) |
| `j-3525ed36-5089-4da7-ba22` | 139.42 @ 214.66 (TTFT 3.65) | 1P4D c192, d32 / p14 | 99b8276fa8 (I), Q38_FORM=b3 | `Q38_FORM=b3f` | as j-44062d3f | stored render |
| `j-a8bff01e-39c7-45d5-96a5` | 64.57 @ 321.27 (TTFT 5.11) | Exos 1P3D c72, d64 / p8 | 2bc75911f5 main package (I) | `Q38_FORM=w3 Q38_PROXY_FORM=w3` | exact (as j-8f66f71f) | REPRODUCE.md row B6 Exos p3c72 (Q38_FORM=w3) |
| `j-6b77f816-02bd-410c-bf57` | 62.64 @ 408.48 (TTFT 4.20) | 1P3D c66, d4 / p8 (HIX P1) | 1ea5a165a7 with Q38_OXPD_FORM=1 | `Q38_FORM=oxk Q38_PROXY_FORM=k Q38_STD=legacy, remove Q38_OXPD_FORM` | exact: oxk package 033a46e02a == 1ea5a165a7:_forms/oxpd/vllm_torchtpu | REPRODUCE.md row B6 HIX P1 p3c66m |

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

Correction (2026-12-01): an earlier revision of this file left `Q38_PROXY_FORM=opener` out of the re-run recipe of the
rows whose proxy is tree `cc23d50903` (cars 1 / 1b / 3, now posted above, and the cars below). Without it, `toy_proxy_server.py` on this branch runs Jiaxin's default proxy
(`304fc5bd16`), not the proxy those cars ran. Each such row now names it.

| Car (job) | Prefill leg ran | Decode leg ran | Re-run here with | Code equality on this branch |
|---|---|---|---|---|
| C1 `q38-b3pdfp4-2d192-r1` (`j-2a7af891-5c63-482d-ab60`) | `Q38_FORM=b3` at M3 `4f6d9fd52b` (dir `fb68add9e6`) | same form, `VLLM_TPU_FP4_DECODE_EXPERTS=1` | `Q38_FORM=b3fa`, proxy `Q38_PROXY_FORM=opener` | exact: `b3fa` == `fb68add9e6` |
| C2 `q38-b3pdfp4-3d192-r1` (`j-3e2d3d20-f94b-4425-8c82`) | `Q38_FORM=b3` at M3 `4f6d9fd52b` (dir `fb68add9e6`) | same form, `VLLM_TPU_FP4_DECODE_EXPERTS=1` | `Q38_FORM=b3fa`, proxy `Q38_PROXY_FORM=opener` | exact: `b3fa` == `fb68add9e6` |
| H1 `q38-pdhx-fp4f0-p6d-c168s4` (`j-9110d143-1620-4c05-810b`) | `Q38_FORM=b3` at `5626375c76` (dir `97d3b886fa`) | `Q38_FORM=q38f` = `5626375c76` + the 9 FP4MK files of `92dc54a842` | prefill `Q38_FORM=b3f`, decode `Q38_FORM=q38fh1`, proxy `Q38_PROXY_FORM=opener` | exact: `b3f`; decode == `q38fh1` `29fe8963e3` (M5's `q38f`) |
| T37w `q38-b3pds16-2d144-r1` (1P2D c144, 16 decode seats; filed, job id added when created) | `Q38_FORM=b3` at M3 `4f6d9fd52b` (dir `fb68add9e6`) | same form, `VLLM_TPU_FP4_DECODE_EXPERTS=1`, the C1 / C2 decode env with 16 seats and 48 extra token buckets (max-num-batched-tokens 128); car file of record sha256 `07a36ae0` | `Q38_FORM=b3fa`, proxy `Q38_PROXY_FORM=opener` | exact: `b3fa` == `fb68add9e6` |
| T37w `q38-b3pds16-2d136-r1` (1P2D c136, 16 decode seats; filed, job id added when created) | `Q38_FORM=b3` at M3 `4f6d9fd52b` (dir `fb68add9e6`) | as 2d144 at c136; car file of record sha256 `f67a9da9` | `Q38_FORM=b3fa`, proxy `Q38_PROXY_FORM=opener` | exact: `b3fa` == `fb68add9e6` |
| C3 `q38-b3pdfp4-2d208-r1` (1P2D c208; filed 2026-12-01 03:45Z, job id added when created) | `Q38_FORM=b3` at M3 `4f6d9fd52b` (dir `fb68add9e6`) | same form, `VLLM_TPU_FP4_DECODE_EXPERTS=1` (the C1 form at c208); car file of record sha256 `b6ead876` | `Q38_FORM=b3fa`, proxy `Q38_PROXY_FORM=opener` | exact: `b3fa` == `fb68add9e6` |

Not a curve point: the MB8 microbench T37x `q38-mb8-wsb-dev` (`j-be1a56de-6d55-443e-8ef8`, Exos bench4, 4 chips, not for the dash)
ran tree `8171214140` = the earlier PD docs commit `c1a9b04fc4` (same `src/` as M4) + the MB8 commits, which are not on this
branch. MB8 lands here as a commit only if it is kept and its proofs pass.

## Non-dash cars on this branch's code (notes only; never posted)

These cars measure step time or a seat form for a lever decision. They are not curve points and never post. They are listed so
the code each one runs is on record.

- b3hp `q38-shg3-b3hp-s16-b1` / `q38-shg3-b3hp-s16-b2` (SHAGARW-4; Exos bench4, 4 chips each; filed 2026-12-01 03:53Z; car files
  sha256 `ef8a4763` / `cf805750`): one-arm STEP of the T37w 2d144 decode leg (FP4 decode, 16 seats) with
  `VLLM_TPU_HOST_PHASES=100`. Tree: the frozen M5 `937074d386` (the `src/` of the curve head under this stack), with
  `Q38_FORM=b3` (`fb68add9e6`, frozen here as `b3fa`).
- B5 STEP `q38-b5c-wsb-dev` (B5-CLIMB; Exos bench4, 4 chips; filed 2026-12-01 03:45Z; car file sha256 `a594a393`): seat-form
  step microbench of the car-1 decode env at 32, 48 and 64 rows. Tree: the frozen car-1 tree `5626375c76`, whose `q38f` dir
  equals this branch's `q38fpk` (`6057773e72`). Its harness `tests_oxpd/megakernel/tpu_bench_wholestep_call.py` is
  `5626375c76`'s; this branch's copy adds 3 lines that pass `hc_fp8` / `hc_fused`, which are inert at 0.
- B1 STEP `q38-b1climb-step-h0` / `q38-b1climb-step-b` (B1-CLIMB; Exos bench4, 4 chips each; filed 2026-12-01 03:58Z; car
  files sha256 `6f1d5955` / `0b4a72f3`): device step picture of the h0 decode env (arm h0) against every lever off (arm b) at
  240-352 rows. Tree: the frozen bench tree `tree_dstksv6_b7261403bd` (main: content-equivalent for B1-CLIMB DEV cars), form
  `b1` (h0's form, tree `37473cc677`, frozen here as `b1h0`; that the bench tree's `b1` dir equals it is not measured here).
- D12 `q38-b5c-p3d-c176s12-dev` (B5-CLIMB; default cluster, 16 chips, 1200 s DEV; filed 2026-12-01 03:45Z, held until the B5
  STEP reads; car file sha256 `b751cef1`): car 1b's form at 12 decode seats (1P3D c176). Tree `5626375c76`; it re-runs here as
  car 1b does (prefill `Q38_FORM=b3f`, decode `Q38_FORM=q38fpk` with `QWEN4_EXP_PACK_MAIN_KV=1`, proxy `Q38_PROXY_FORM=opener`).
  If it is promoted, its 3600 s car gets a row in the in-flight table above.

## D2: draft-KV zeroed share (disclosure)

D2 is the share of draft-KV rows a decode zeroed out of the rows that landed (`rows_zeroed / rows_landed` on the 'Qwen PD F2
draft KV' log line; a conversation that leaves its owner decode loses its draft KV). **Rule from 2026-12-01 (user ruling
03:3xZ): every new post on either curve needs D2 < 0.10.** Points already posted above 0.10 stay posted with this disclosure
and are replaced as re-runs with the zeroing fix land.

| Posted job | D2 | Source |
|---|---|---|
| `j-1e2374fb` (car 1b) | 0.0707 (max over decodes) | post package 2026-12-01 03:40Z |
| `j-420f9399` (car 1) | 0.0751 | post package 2026-12-01 03:40Z |
| `j-7fe3907d` (car 3) | 0.0877 | post package 2026-12-01 03:40Z |
| `j-2cac7223` (FP4 B6, Exos) | 0.0748 | FILLRD-3 audit 2026-12-01 |
| `j-c275c999` (h0) | **0.5948** (over the bar, disclosed) | FILLRD-3 audit 2026-12-01 (M; in-pod reader `j-4e2d1860`) |
| `j-0e5adfa9` (C2-f c184) | **0.3028** (over the bar, disclosed) | B1-CLIMB 2026-12-01 (M; in-pod reader `j-4e2d1860`) |
| `j-23d6b74d` (C2-f c176) | **0.2872** (over the bar, disclosed) | B1-CLIMB 2026-12-01 (M; in-pod reader `j-4e2d1860`) |
| `j-d2c09973` (W1-1) | 0.068-0.072 | XPD-4 audit 2026-11-29 |
| `j-4af87005` (T35v) | 0.072-0.082 | XPD-4 audit 2026-11-29 |
| `j-44062d3f` (B3 238.17) | **0.37 / 0.40** (over the bar, disclosed) | XPD-4 audit 2026-11-29 |
| `j-3e719845`, `j-ae47c037`, `j-57e28d43`, `j-06309a47`, `j-9c7a0e4c` (the B4 1P2D points) | **0.19-0.32** (range over the five; over the bar, disclosed) | XPD-4 audit 2026-11-29 |
| the HIX x > 400 points (`j-52573012`, `j-64d5ef35`; decode cap 4) | **0.31-1.14** (the audit gives only the range over its 5 HIX x > 400 points; that these two are among them is inferred; over the bar, disclosed) | XPD-4 audit 2026-11-29 |

The values marked 'in-pod reader `j-4e2d1860`' were re-read inside a CDK CPU pod by `q38-cpu-d2rd-r1` =
`j-4e2d1860-8d43-4f47-9571` (FILLRD-4, 2026-12-01 04:32Z) from each job's own decode logs; each one equals the earlier
streamed read.

Context only (not posted): the same reader gives the hix-form PD cars T80w b `j-08f6872c` 1.1356, a1 `j-9dfbeca7` 1.0002
and a2 `j-c15b0b19` 0.9092 (max over 4 decodes), so a hix PD point waits for the zeroing fix.

Not measured: `j-9d4d616e`. The XPD-4 audit (reports/runs.md, LEAD 2026-11-29T19:15:45Z)
covered the 19 multi-decode points posted then; of the points it passed, T35z `j-3525ed36` is now in 'Formerly posted', and its
five Exos points (1.46-2.03) are taken to be the w3 rows (inferred), also formerly posted.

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
     That form is owed. The "exact" in their rows is for the package bytes before the Exos patch. All five are no longer posted
     (untagged as dominated on 2026-12-01 03:40Z).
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
   Never edit a frozen form (`k_*`, `oxk`, `w3`, `b1f`, `b3f`, `q38fpk`, `q38fx`, `b1h0`, `b3fa`, `q38fh1`, `hixf`, `q38fxp`) or Jiaxin's main package / `_forms/oxpd` in a q38
   lever commit.
2. **CPU proof before any car:** key unset == the parent commit (compile factors, the touched kernels' jaxpr at the served shapes,
   the form's tests), key set == the intended change, planted mutants caught; plus the M1124 kit with the living form's FORMHASH
   re-pinned. Pre-state it in runs.md.
3. **Then the car**, from this branch's tree. A point that is posted gets a row in this file in the same push.

## Proofs of record for this tree

- Head proved: `937074d386` (M5 = `af05b50fa8` M4 + frozen forms `q38fpk` / `q38fx`; SRC `dd0b78ba58`). The pushed merge
  commit `58d51f8563` joined the previous head of this branch with M5 and added only `CURVE_POINTS.md`; this file's commit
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
  - Other lever
  commit MKGLUE waits for its own proof; MB8 is parked.
- On top of STARTUP-1: PRECKEY-LOG (log-only path lines for the decode precision keys, 2 files of the living `q38f`; proof of
  record: the PKLOG CPU job `j-ef857526-5a72-4f1b-8667` PASS, 6 / 6 legs, on its own commit `84fee9ba50`, whose parent is the
  pushed PD head; the stack carries the same 2 blobs). Then the `q38fxp` commit (the form dir, its gate name and gate test; no living form changes). Its proof is
  PS-A above: the M1124 form row and FORMHASH pin for `q38fxp`, the planted-byte mutant MFXP caught, and the FXP PAIRKV rows
  12 / 12 under `q38fxp`, and the controls: the same init rows fail under `q38fx` (v2a), and a direct probe shows `q38fx`
  refusing `QWEN4_EXP_PACK_MAIN_KV=1` while `q38fxp` does not (v2b).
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
- `b1h0` (`j-c275c999`) is exact by tree id against `b7261403bd`'s `b1`; `j-2cac7223` is exact on `q38fx` (P1b F row).
- Read results (exit codes, last lines, log md5s): reports/runs.md under CURVEBR-2, CURVEBR-3, CURVEBR-4, CURVEBR-5, CURVEBR-6, CURVEBR-7, CURVEBR-8 and CURVEBR-9.
