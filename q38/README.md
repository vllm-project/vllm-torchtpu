# Q3.8 PD-tuned points: code and configuration

This branch is `02357a04bba36d92ee4e1b2e2fdf15135821795b` (`hhb/qwen38-flash-1130-final`) with one commit on top that adds only this `q38/` directory. No file outside `q38/` was changed.

## What the posted points ran

- **vLLM code.** Each job mapped a copy of this commit's `src/` over the image's `/root/cloud-devkit/vllm-torchtpu/src` on prefill and decode. It also mapped `examples/disagg/toy_proxy_server.py` as the proxy on prefill. For all 10 points, every file of the job's uploaded copy (`gs://cloud-devkit/jobs/<id>/mapped-dirs/*src.tar.gz` and `*proxy.tar.gz`) has the same sha256 as this commit: 1117 `src/` files plus the proxy.
- **Image.** `us-central1-docker.pkg.dev/cloud-tpu-inference-test/inferencex/vllm:hhb-qwen38-flash-1130-final-02357a04`. The rest of the repo comes from the image. Its contents were not inspected.
- **Configuration.** The PD tuning is entirely in the create-time parameters (`params/`) and the CDK recipe (`recipe/`).
- **Raiden / tpu_sync.** A private tpu_sync wheel was installed on prefill and decode (`tpu_sync_wheel/`).
- **W0 program data.** Decode reads the W0 program from `/root/w0root` (`w0/`).

## Points

All points ran on `cdk-tpu-exos` with recipe name `infx-qwen38-flash-agentx-disagg`. y is Mtok/$ and x is p90 interactivity in tok/s.

| Point | Job id | Sheet | y @ x | Form | Params file | Recipe file |
|---|---|---|---|---|---|---|
| B1 | `j-67f3914f-ea2d-4d71-a8d4` | pdtune + combined | 187.26 @ 291.25 | 1P3D, CC 192 | `params/B1_c192_1p3d__j-67f3914f-ea2d-4d71-a8d4.params.txt` | `...disagg.exos19annup2mg1.jsonnet` |
| C210 | `j-bfdf40d9-bdc7-42a2-b4d2` | pdtune + combined | 204.20 @ 286.52 | 1P3D, CC 210 | `params/C210_c210_1p3d__j-bfdf40d9-bdc7-42a2-b4d2.params.txt` | `...disagg.exos19annup2mg1.jsonnet` |
| R180 | `j-bfd5670c-58f1-4d5e-b726` | pdtune + combined | 174.42 @ 291.89 | 1P3D, CC 180 | `params/R180_c180_1p3d__j-bfd5670c-58f1-4d5e-b726.params.txt` | `...disagg.exos19annup2mg1.jsonnet` |
| c176 | `j-0ed43a29-efec-4107-9796` | pdtune + combined | 228.12 @ 273.58 | 1P2D, CC 176 | `params/c176_1p2d__j-0ed43a29-efec-4107-9796.params.txt` | `...disagg.exos19annup2mg1.jsonnet` |
| c174 | `j-93c881be-b3c8-4ab8-bda1` | pdtune + combined | 224.89 @ 274.37 | 1P2D, CC 174 | `params/c174_1p2d__j-93c881be-b3c8-4ab8-bda1.params.txt` | `...disagg.exos19annup2mg1.jsonnet` |
| t8s256 | `j-45aa0949-2951-4fbd-bbc6` | combined | 285.33 @ 256.92 | 1P2D, CC 256 | `params/t8s256_c256_1p2d__j-45aa0949-2951-4fbd-bbc6.params.txt` | `...disagg.exos19annup2mg1.jsonnet` |
| s248c2r1 | `j-cfa1cb46-1d35-4dec-9ffc` | combined | 289.33 @ 253.97 | 1P2D, CC 248, no tail skip | `params/s248c2r1_c248_1p2d__j-cfa1cb46-1d35-4dec-9ffc.params.txt` | `...disagg.exos19annup2mg1.jsonnet` |
| t196r1 | `j-f76b2b7d-8360-4c24-b0e0` | combined | 251.84 @ 266.53 | 1P2D, CC 196 | `params/t196r1_c196_1p2d__j-f76b2b7d-8360-4c24-b0e0.params.txt` | `...disagg.exos19annup2mg1.jsonnet` |
| r176 | `j-58a3a705-add2-42d6-be6b` | combined | 319.48 @ 188.03 | 1P1D, CC 176, MNS 64, W0 dual | `params/r176_c176_1p1d__j-58a3a705-add2-42d6-be6b.params.txt` | `...disagg.jsonnet` |
| d240t330 | `j-5ec76b94-8d18-4928-bd5c` | combined | 393.79 @ 172.50 | 1P1D, CC 240, MNS 64, W0 dual | `params/d240t330_c240_1p1d__j-5ec76b94-8d18-4928-bd5c.params.txt` | `...disagg.jsonnet` |

The recipe files are under `recipe/recipes/inferencex/qwen-3.8/`. Each params file's sha256 equals the params hash our job registry recorded for that job at create time. Its `CLIENT_CONCURRENCIES` and `DECODE_REPLICAS` match the job's rendered recipe. The as-run JobSet of each job is at `gs://cloud-devkit/jobs/<id>/recipe.yaml`. The recipe source the job used is next to it as `recipe.raw.yaml`.

## Layout

| Path | What it is | Checked against |
|---|---|---|
| `params/` | 10 create-time parameter files, one `KEY=VALUE` per line | Registry params hash (sha256 prefix), rendered CC and replicas |
| `recipe/recipes/inferencex/qwen-3.8/infx-qwen38-flash-agentx-disagg.exos19annup2mg1.jsonnet` | Recipe used by 8 points | Byte-identical to those jobs' `recipe.raw.yaml` |
| `recipe/recipes/inferencex/qwen-3.8/infx-qwen38-flash-agentx-disagg.jsonnet` | Recipe used by r176 and d240t330 | Byte-identical to those jobs' `recipe.raw.yaml` |
| `recipe/recipes/lib/` | The 9 library files the recipes import (`cdk.agentx`, `cdk.common`, `cdk.eval`, `cdk.exos`, `cdk.llmd`, `cdk_gcs.py`, `exos_topology.libsonnet`, `exos_vllm.libsonnet`, `longbench_v2.py`) | Copied from the recipe root. They are not stored with the job, so they could not be checked against an as-run copy. They are identical in both recipe roots used, and their files are dated 2026-12-08, before every job. |
| `tpu_sync_wheel/` | `WHEEL.sha256` and the source patch | See below |
| `w0/` | The two W0 program files, their plans and their module stores, plus a manifest of the whole W0 tree | Byte-identical to the as-run W0 tarball of B1 |
| `SOURCES.tsv` | Every added file with its sha256 and the path it was copied from | |

## tpu_sync wheel (private)

- **Wheel.** `tpu_sync_torch-0.0.1.dev20261112161350-1_q38wbe_9d19c961evict-cp312-cp312-manylinux_2_31_x86_64.whl`, sha256 `89559f01c5cf956cdcea657c1ac04505517ac4d2fb34fd0c7b8dca567308b623`, 46,362,020 bytes.
- **Where it lives.** `gs://cloud-devkit/wheels/` (the recipe copies it from `/exos/gcs/cloud-devkit/wheels/`). The recipe installs it into `/tmp/raiden_override` and puts that directory first on `PYTHONPATH`.
- **Status.** This is a private q38 build and was disclosed to IX. The wheel binary is not committed here.
- **Source.** It is `google/tpu-sync` commit `9d19c96139f7876c8a9e0a0e06d6d7bec9934234` (Benliang Wang, 2026-11-12, "Accept a torch view whose leading dimension is a whole multiple of its base buffer's") plus one local commit `6446ddb2a062` ("bind KVCacheStore.evict over KVCacheStore::Evict", never pushed).
- **The patch.** That local commit is `tpu_sync_wheel/q38-evict_9d19c961..6446ddb2.diff`: 2 files, +34 / -11. Applying it to `9d19c961` reproduces the tree of `6446ddb2` exactly (tree `3dc57bab`).
- **Build.** The wheel was built by CPU job `j-62717e5f` on 2026-11-19 against the image's torch_tpu 0.2.0.

## W0 program data

- **What decode reads.** Decode sets `VLLM_TPU_W0_PROGRAM=/root/w0root/w0-1561cc08.json`. The two 1P1D points also use `w0-5508ecb0.json`.
- **What a program file names.** Each program file names a `plan`, a `module` store and a `root`.
- **What is committed.** The two program files, both plans and both module JSONs, under their original relative paths.
- **What is not committed.** `root` is a 478 MB snapshot of a separate code base (Compare / bottomup / parasim, rev `2e6116785`, 2669 files, with single files up to 45 MB). The other files of the module stores are also left out. These do not belong in this repo.
- **Where to get the full tree.** It is the job's own upload, `gs://cloud-devkit/jobs/j-67f3914f-ea2d-4d71-a8d4/mapped-dirs/03-tree_hhbtkk_w0_v1.tar.gz` (340 MB). `w0/MANIFEST_tree_hhbtkk_w0_v1.sha256` lists all 2690 files, and that tarball matches it file for file.

## How to reproduce one point with cdk

1. Check out this branch. Use a cloud-devkit recipes checkout as `CDK_ROOT_DIR`.
2. Copy `q38/recipe/recipes/...` into that checkout at the same relative paths.
3. In its `recipes.yml`, point the `infx-qwen38-flash-agentx-disagg` entry's `k8s_file` at the recipe file named in the table. This is what our recipe roots did.
4. Put the W0 tree from the tarball above in a local directory.
5. Create the job, passing every line of the point's params file as an argument:

```
mapfile -t V < q38/params/B1_c192_1p3d__j-67f3914f-ea2d-4d71-a8d4.params.txt
CDK_ROOT_DIR=<recipes checkout> cdk job create infx-qwen38-flash-agentx-disagg --cluster cdk-tpu-exos "${V[@]}" \
  --pending-timeout-seconds=7200 --active-deadline-seconds=14400 \
  --map-dir "$PWD/src:prefill:/root/cloud-devkit/vllm-torchtpu/src" \
  --map-dir "$PWD/src:decode:/root/cloud-devkit/vllm-torchtpu/src" \
  --map-dir "$PWD/examples/disagg:prefill:/root/cloud-devkit/vllm-torchtpu/examples/disagg" \
  --map-dir "<w0 tree dir>:decode:/root/w0root"
```

6. Compare your render (`cdk recipe render ...` with the same arguments) against the job's as-run `gs://cloud-devkit/jobs/<id>/recipe.yaml`. Apart from job ids and map-dir source paths, they should match.

The original jobs mapped a proxy directory that held only `toy_proxy_server.py`. Mapping `examples/disagg` brings in the other files there as well.
