# Reproduce a PD run on CDK

On the CDK VM, from a checkout of this branch, after registering the recipes below once (then
`export RECIPE=<user>-dsv41-workbench`):

```bash
bash scripts/dsv41_bench/cdk/pd_run.sh base     # ~2 h: two v7x-8 workbenches, 3600 s AgentX at 800 users
```

It creates P and D, runs smoke and the measured window from this checkout's HEAD on the pinned image,
copies P's outbox to `./pd-base/`, releases both pods and prints the verdict and `pd_score.py`
(M tok/$ against GB300). `../probes/README.md` (Baseline) has the expected numbers.
`CLUSTER=cloud-tpu-shared-capacity` runs it on that cluster; the script header lists the other knobs.

The submission layout is several P hosts and one v7x-16 D. It is measured directly, on all its chips:

```bash
CLUSTER=cloud-tpu-shared-capacity-cdk K_P=2 CLIENT_POD=1 D_TOPO=dp16 PHASES='smoke 2' SYS_USERS=1280 SYS_SLOTS=20 \
  bash scripts/dsv41_bench/cdk/pd_run.sh sys
```

It takes ~2 h 15 min, ~50 min of it D's cold start. Expected (3600 s each, 1,280 users, 16 scored
chips, 20 slots measured on
badf128542, 24 slots on 5e8098a4b6):

| `SYS_SLOTS` | M tok/$ | x | TPOT p90 | errors |
|---|---|---|---|---|
| 20 | 1,175 | 149.9 | 6.67 ms | 0.09% |
| 24 | 1,240 | 133.6 | 7.48 ms | 0.14% |

Earlier 20-slot runs gave 1,158 at 147.5 and 1,163 at 148.0. The 128-row decode step landed after
these runs; alone it took the mean step from 21.73 to 21.60 ms (1,172 at 149.3).

The first P host runs the proxy over every P host's ranks and the client; the others only serve.
`CLIENT_POD=1` gives the proxy and client a host of their own (at 1,024 users they needed ~75 GiB,
which a P pod at its 900 GiB limit does not have); its chips are not scored.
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
