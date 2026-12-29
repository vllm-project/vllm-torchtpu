# Reproduce a PD run on CDK

On the CDK VM, from a checkout of this branch, after registering the recipes below once (then
`export RECIPE=<user>-dsv41-workbench`):

```bash
bash scripts/dsv41_bench/cdk/pd_run.sh base     # ~2 h: two v7x-8 workbenches, 3600 s AgentX at 800 users
```

It creates P and D, runs smoke and the measured window from this checkout's HEAD on the pinned image,
copies P's outbox to `./pd-base/`, releases both pods and prints the verdict and `pd_score.py`
(M tok/$ against GB300). `../probes/README.md` (Baseline) has the expected numbers.
It runs on `cloud-tpu-shared-capacity-cdk`; the script header lists the other knobs.

The submission layout is several P hosts and one v7x-16 D. It is measured directly, on all its chips:

```bash
CLUSTER=cloud-tpu-shared-capacity-cdk K_P=2 CLIENT_POD=1 D_TOPO=dp16 PHASES='smoke 2' SYS_USERS=1280 SYS_SLOTS=21 \
  bash scripts/dsv41_bench/cdk/pd_run.sh sys
```

It takes ~2 h 25 min with a cold compile cache, ~60 min of it D's start; later runs restore the cache.
Expected (3600 s each, 1,280 users, 16 scored chips; 21 slots measured on 723467de87, 20 on badf128542, 24 on 5e8098a4b6):

| `SYS_SLOTS` | M tok/$ | x | TPOT p90 | errors |
|---|---|---|---|---|
| 21 | 1,302 | 160.9 | 6.22 ms | 0.04% |
| 20 | 1,175 | 149.9 | 6.67 ms | 0.09% |
| 24 | 1,240 | 133.6 | 7.48 ms | 0.14% |

Use 21: its 126 rows fill the 128-row step. 22 slots need the 192-row step, 1.9 ms slower.

Our best point per dollar feeds two D slices from three P hosts (28 scored chips):

```bash
CLUSTER=cloud-tpu-shared-capacity-cdk K_P=3 K_D=2 CLIENT_POD=1 D_TOPO=dp16 PHASES='smoke 2' SYS_USERS=1280 SYS_SLOTS=21 \
  bash scripts/dsv41_bench/cdk/pd_run.sh sys32
```

Users and slots are per D. Each D has its own proxy, client and half of the P ranks, and prints its
own summary row (`d0/`, `d1/`), scored on 14 chips. Expected (3600 s, 0d80ae8260): 1,484 at x 177.5
and 1,481 at x 177.0, errors 0.27% and 0.30%; 1,482 for the 28 chips together (1,405 at x 182 with
1aba2b9301). On one D slice and 12 P ranks (14 chips, 1500 s) expect 1,357 at x 179.2: a short run
includes more of the cache fill. An exact repeat of a short run moved M tok/$ by 0.1% and x by 1%.
The errors are empty responses; prefill/decode runs have them and colocated runs do not.
Before D held both Engram tables in HBM: 1,392 at x 165 on 28 chips. The users fill the prefill hosts'
420 GiB caches: at 360 GiB the same load gives 1,200.

The first P host runs the proxy over every P host's ranks and the client; the others only serve.
`CLIENT_POD=1` gives the proxy and client a host of their own (at 1,024 users they needed ~75 GiB,
which a P pod with a 420 GiB cache does not have); its chips are not scored.
`CLUSTER=cloud-tpu-shared-capacity-cdk` holds both v7x-8 and v7x-16 slices in one cluster.

## CDK recipes

Copies of the Cloud DevKit recipes the probes run in, pinned with the code that runs in them.
CDK resolves recipes from its own checkout (`recipes.yml`), so on a new CDK host copy these three
files to `recipes/experimental/<user>/vllm-torchtpu-dsv41-flash/` and register them:

```yaml
- name: "<user>-dsv41-workbench"
  description: "v7x-8 workbench that runs task archives from its output prefix"
  k8s_file: "recipes/experimental/<user>/vllm-torchtpu-dsv41-flash/dsv41-workbench.jsonnet"
- name: "<user>-dsv41-workbench-dp16"
  description: "v7x-16 workbench: DP16 decode bench, or a task's run.sh on both hosts"
  k8s_file: "recipes/experimental/<user>/vllm-torchtpu-dsv41-flash/dsv41-workbench-dp16.jsonnet"
```

`pd_run.sh` uses `RECIPE=<user>-dsv41-workbench` (default `shyhuang-dsv41-workbench`).
Per-run settings never go in a recipe: pass `IMAGE=<digest>` and `TASK_TIMEOUT_S` as job variables,
and put engine settings in `../probes/p.env` (see `../probes/README.md`, Baseline).
`--cluster <name>` on `cdk job create` picks the cluster; keep P and D on the same one.
