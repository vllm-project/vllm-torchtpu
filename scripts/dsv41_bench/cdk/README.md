# CDK recipes for the PD probes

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

Per-run settings never go in a recipe: pass `IMAGE=<digest>` and `TASK_TIMEOUT_S` as job variables,
and put engine settings in `../probes/p.env` (see `../probes/README.md`, Baseline).
`--cluster <name>` on `cdk job create` picks the cluster; keep P and D on the same one.
