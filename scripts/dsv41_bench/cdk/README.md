# Reproduce a PD run on CDK

On the CDK VM, from a checkout of this branch, after registering the recipe below once:

```bash
bash scripts/dsv41_bench/cdk/pd_run.sh base     # ~2 h: two v7x-8 workbenches, 3600 s AgentX at 800 users
```

It creates P and D, runs smoke and the measured window from this checkout's HEAD on the pinned image,
copies P's outbox to `./pd-base/`, releases both pods and prints the verdict and `pd_score.py`
(M tok/$ against GB300). `../probes/README.md` (Baseline) has the expected numbers.
`CLUSTER=cloud-tpu-shared-capacity` runs it on that cluster; the script header lists the other knobs.

## CDK recipes

Copies of the Cloud DevKit recipes the probes run in, pinned with the code that runs in them.
CDK resolves recipes from its own checkout (`recipes.yml`), so on a new CDK host copy these three
files to `recipes/experimental/<user>/vllm-torchtpu-dsv41-flash/` and register them:

```yaml
- name: "<user>-dsv41-workbench"
  description: "v7x-8 workbench that runs task archives from its output prefix"
  k8s_file: "recipes/experimental/<user>/vllm-torchtpu-dsv41-flash/dsv41-workbench.jsonnet"
- name: "<user>-dsv41-workbench-dp16"
  description: "v7x-16 DP16 decode workbench"
  k8s_file: "recipes/experimental/<user>/vllm-torchtpu-dsv41-flash/dsv41-workbench-dp16.jsonnet"
```

`pd_run.sh` uses `RECIPE=<user>-dsv41-workbench` (default `shyhuang-dsv41-workbench`).
Per-run settings never go in a recipe: pass `IMAGE=<digest>` and `TASK_TIMEOUT_S` as job variables,
and put engine settings in `../probes/p.env` (see `../probes/README.md`, Baseline).
`--cluster <name>` on `cdk job create` picks the cluster; keep P and D on the same one.
