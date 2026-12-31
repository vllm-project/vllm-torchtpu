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

It takes ~1 h 45 min once the nodes are up. The servers take ~23 min of it with a cold compile cache (D ~20, P ~23);
later runs restore the cache.
Expected (3600 s each, 1,280 users, 16 scored chips; 21 slots measured on 723467de87, 20 on badf128542, 24 on 5e8098a4b6):

| `SYS_SLOTS` | M tok/$ | x | TPOT p90 | errors |
|---|---|---|---|---|
| 21 | 1,302 | 160.9 | 6.22 ms | 0.04% |
| 20 | 1,175 | 149.9 | 6.67 ms | 0.09% |
| 24 | 1,240 | 133.6 | 7.48 ms | 0.14% |

Use 21: its 126 rows fill the 128-row step. 22 slots need the 192-row step, 1.9 ms slower.

Our best point per dollar feeds two D slices from three P hosts (28 scored chips):

```bash
CLUSTER=cloud-tpu-shared-capacity-cdk K_P=3 K_D=2 CLIENT_POD=1 D_TOPO=dp16 PHASES='smoke 2' SYS_USERS=1472 SYS_SLOTS=21 \
  bash scripts/dsv41_bench/cdk/pd_run.sh sys32
```

Users and slots are per D. Each D has its own proxy, client and half of the P ranks, and prints its
own summary row (`d0/`, `d1/`), scored on 14 chips. Expected (3600 s; a repeat agrees within 1% in M tok/$
and in x):

| Tree | Users | M tok/$, 28 chips | x | `d0` | `d1` | errors |
|---|---|---|---|---|---|---|
| 52f372560c | 1,472 | 1,929 | 209.8 | 1,924 at 210.0 | 1,933 at 209.5 | 0.00% |
| 52f372560c, repeat | 1,472 | 1,915 | 208.0 | 1,922 at 207.7 | 1,908 at 208.2 | 0.00% |
| 52f372560c without the early pull (`D_PRELOAD=0`) | 1,472 | 1,907 | 206.2 | 1,914 at 206.5 | 1,899 at 205.9 | 0.00% |
| f0b7a954c8 | 1,408 | 1,874 | 208.9 | 1,870 at 208.3 | 1,879 at 209.5 | 0.00% |
| f0b7a954c8, repeat | 1,408 | 1,875 | 207.5 | 1,877 at 209.1 | 1,874 at 205.8 | 0.00% |
| e9a9dc1c1e | 1,280 | 1,681 | 204.1 | 1,681 at 203.1 | 1,681 at 204.9 | 0.00% |
| e9a9dc1c1e, repeat | 1,280 | 1,678 | 204.1 | 1,679 at 204.7 | 1,677 at 203.8 | 0.00% |
| 8b2e0d4306 | 1,280 | 1,474 | 173.6 | 1,467 at 173.0 | 1,482 at 174.3 | 0.00% |
| 0d80ae8260 | 1,280 | 1,482 | 177.2 | 1,484 at 177.5 | 1,481 at 177.0 | 0.27%, 0.30% |

52f372560c pulls the KV of the next two requests of each D rank while its rows are busy (`D_PRELOAD`, default 2).
The two runs average 1,922 at x 208.9: 1.22x the GB300 NVL72 Dynamo vLLM curve of 2026-12-23 and 1.07x its
Dynamo SGLang curve.

f0b7a954c8 relays the streams from eight proxy processes. One process was full at 1,408 users and added about
0.7 s to each request.

0d80ae8260's errors are empty responses: a request read another request's pages, fixed in 8b2e0d4306.
e9a9dc1c1e has the merged kernels, KV in 32 pieces and the staged expert weights.

Accuracy through P, the KV transfer and D (GSM8K, ten passes, real draft rejection; 12 chips, ~45 min):

```bash
CLUSTER=cloud-tpu-shared-capacity-cdk K_P=1 K_D=1 D_TOPO=dp16 PHASES='smoke gsm8k' SYS_SLOTS=4 \
  bash scripts/dsv41_bench/cdk/pd_run.sh acc
```

Expected: a mean of 90.0% to 90.6% strict (90.30% on 47f3b21b2b). Four slots keep the D ranks full, so 95% of the
requests take the early pull; with 21 slots none does.

For an A/B use one D slice and 12 P ranks (14 scored chips, 1500 s, ~1 h 10 min):

```bash
CLUSTER=cloud-tpu-shared-capacity-cdk K_P=2 P_RANKS="0 12" SYS_CHIPS=14 CLIENT_POD=1 D_TOPO=dp16 PHASES='smoke 2' \
  SYS_USERS=1280 SYS_SLOTS=21 AGENTX_SECONDS=1500 bash scripts/dsv41_bench/cdk/pd_run.sh ab
```

Expect 1,549 at x 202.6 on d96b889e3a, 1,529 at x 202.3 on dd9634ad1e (measured without its two small decode fixes),
1,533 at x 197.7 on 26027a2da9, and 1,433 at x 173.0 on 249d39c7d8, before the merged kernels. The first three had
0.00% errors.
A short run scores lower than an hour run because it includes more of the cache fill. Repeats of a short run differ
by 0.1% to 1.2% in M tok/$ and 1% in x. These rows are with 1,280 users and
the one-process proxy; compare only runs with the same number of users. A trace in the window (`D_TRACE_AT`) stops every stream for ~40 s: do not score
such a run.

The first P host runs the proxy over every P host's ranks and the client; the others only serve.
`CLIENT_POD=1` gives the proxy and client a host of their own (at 1,024 users they needed ~75 GiB,
which a P pod with a 512 GiB cache does not have); its chips are not scored.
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
