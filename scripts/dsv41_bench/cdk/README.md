# Reproduce a PD run on CDK

## The best result

On a host where `cdk` and `gcloud` work. The run takes 32 v7x chips for about two hours: three v7x-8 for prefill, two
v7x-16 for decode (28 scored chips) and one v7x-8 host for the proxy and the client.

```bash
git clone -b dsv41-integration-final https://github.com/vllm-project/vllm-torchtpu.git && cd vllm-torchtpu
bash scripts/dsv41_bench/cdk/register_recipes.sh ~/cloud-devkit "$USER"   # once: your cloud-devkit checkout, your name
export RECIPE="$USER-dsv41-workbench"

K_P=3 K_D=2 CLIENT_POD=1 D_TOPO=dp16 PHASES='smoke 2' SYS_USERS=1600 SYS_SLOTS=21 \
  bash scripts/dsv41_bench/cdk/pd_run.sh best
```

The last line says whether to use the score:

```text
PASS pd-best: 2,085 M tok/$ at x 223.8
```

Expect 2,085 and x 223.8, both within 1% (175e1f9399, one hour on half of the machines). `FAIL` names the check that
failed; do not use that score, run again.
`pd_run.sh` takes a new name each time, creates its own machines and gives them back at the end.

| Message | What to do |
|---|---|
| `workbench ... not ready after 180 min` | the cluster is full: see `cdk usage --cluster cloud-tpu-shared-capacity-cdk`, run again later |
| `P pod restarted (reclaimed); rerun` | the cluster took a node back: run again |
| `server failed: <path> has its log` | read that log; the machines stay up 30 to 40 min, and the line says how to reuse them |
| `FAIL ... decode step too slow`, `slices differ` | the run was disturbed: run again |

The first start compiles for about 23 min; later ones restore the compile cache.

Accuracy through the same servers (GSM8K, ten passes, real draft rejection; 12 chips, ~45 min):

```bash
K_P=1 K_D=1 D_TOPO=dp16 PHASES='smoke gsm8k' SYS_SLOTS=4 bash scripts/dsv41_bench/cdk/pd_run.sh acc
```

Expect a mean of 90.0% to 90.6% strict (90.06% on da110d94cc, 90.61% on b28dcfbb9b, 90.21% on 50aa892d8d). Four slots
keep the D ranks full, so 95% of the requests take the early KV pull; with 21 slots none does.

Ten passes over the test split tell two trees apart only from about 0.6 points on. To compare two trees, run each with
`GSM_SPLIT=train` (7,468 questions, ten passes in about 7 min) and pair the questions: that resolves 0.25 points.
175e1f9399 reads 90.33% there, da110d94cc 90.45% and b28dcfbb9b 90.39%; ten passes of one tree spread by 0.14 points.

## Measured results

`SYS_USERS` and `SYS_SLOTS` are per D. Each D has its own proxy, client and half of the P ranks, and is scored on 14
chips (`d0/`, `d1/`). 3600 s each:

| Tree | Users | M tok/$, 28 chips | x | `d0` | `d1` | errors |
|---|---|---|---|---|---|---|
| 175e1f9399 | 1,600 and 1,664 | 2,043 | 224.6 | 2,085 at 223.8 | 2,000 at 225.3 | 0.00% |
| da110d94cc | 1,536 and 1,600 | 2,052 | 224.8 | 2,047 at 225.6 | 2,058 at 223.9 | 0.00% |
| b28dcfbb9b | 1,536 and 1,600 | 2,029 | 225.8 | 2,038 at 226.0 | 2,021 at 225.6 | 0.00% |
| 72c6ed8d59 | 1,536 | 2,026 | 226.0 | 2,024 at 226.1 | 2,027 at 225.9 | 0.00% |
| 72c6ed8d59, repeat | 1,536 | 2,029 | 226.1 | 2,032 at 226.2 | 2,026 at 226.0 | 0.00% |
| 50aa892d8d | 1,536 | 2,008 | 205.2 | 2,004 at 204.5 | 2,012 at 205.8 | 0.00% |
| 50aa892d8d, repeat | 1,536 | 2,004 | 204.1 | 2,003 at 203.4 | 2,005 at 204.7 | 0.00% |
| 50aa892d8d | 1,472 | 1,957 | 204.2 | 1,957 at 202.8 | 1,957 at 205.6 | 0.00% |
| 52f372560c | 1,472 | 1,929 | 209.8 | 1,924 at 210.0 | 1,933 at 209.5 | 0.00% |
| 52f372560c, repeat | 1,472 | 1,915 | 208.0 | 1,922 at 207.7 | 1,908 at 208.2 | 0.00% |
| 52f372560c without the early pull (`D_PRELOAD=0`) | 1,472 | 1,907 | 206.2 | 1,914 at 206.5 | 1,899 at 205.9 | 0.00% |
| f0b7a954c8 | 1,408 | 1,874 | 208.9 | 1,870 at 208.3 | 1,879 at 209.5 | 0.00% |
| f0b7a954c8, repeat | 1,408 | 1,875 | 207.5 | 1,877 at 209.1 | 1,874 at 205.8 | 0.00% |
| e9a9dc1c1e | 1,280 | 1,681 | 204.1 | 1,681 at 203.1 | 1,681 at 204.9 | 0.00% |
| e9a9dc1c1e, repeat | 1,280 | 1,678 | 204.1 | 1,679 at 204.7 | 1,677 at 203.8 | 0.00% |
| 8b2e0d4306 | 1,280 | 1,474 | 173.6 | 1,467 at 173.0 | 1,482 at 174.3 | 0.00% |
| 0d80ae8260 | 1,280 | 1,482 | 177.2 | 1,484 at 177.5 | 1,481 at 177.0 | 0.27%, 0.30% |

175e1f9399 shortens a prefill forward from 58.4 to 55.8 ms: the output projection reads its weights once per 1,024 rows,
and up to three ranks score chunks of the longest context. At 1,600 users that is 2,085 against 2,058: 1.41x the vLLM
curve and 1.21x the SGLang curve at x 223.8. 1,664 users still score less: fewer prompts stay in the chips' cache.

da110d94cc shortens a prefill forward from 60.1 to 58.2 ms: the mHC kernel makes the rows the experts send, one gather
brings them from all eight ranks, and the shared expert runs while they travel. The prefill ranks now wait for
requests 5 to 7% of the time, so 1,600 users score as much as 1,536.

b28dcfbb9b starts the prefill experts when the last activation gather lands, 27 to 31 us a layer earlier. Its half at
1,536 users scores 2,038, against 2,024 and 2,032 before; 1,600 users (`d1`) are not better.

72c6ed8d59 keeps the workers off the 16 CPUs that serve the network card's interrupts, where one late rank held up the
other 15. A decode step takes 14.84 ms instead of 15.48. Its two runs average 2,027 at x 226.1: 1.38x the GB300 NVL72
Dynamo vLLM curve of 2026-12-23 and 1.19x its Dynamo SGLang curve.

50aa892d8d shortens a prefill step from 66 to 60 ms: the prefill ranks share one host Engram table, and the copies from
the host cache run in slices.

52f372560c pulls the KV of the next two requests of each D rank while its rows are busy (`D_PRELOAD`, default 2).

f0b7a954c8 relays the streams from eight proxy processes. One process was full at 1,408 users and added about
0.7 s to each request.

0d80ae8260's errors are empty responses: a request read another request's pages, fixed in 8b2e0d4306.
e9a9dc1c1e has the merged kernels, KV in 32 pieces and the staged expert weights.

## A/B runs

For an A/B use one D slice and 12 P ranks (14 scored chips, 1500 s, ~1 h 10 min):

```bash
K_P=2 P_RANKS="0 12" SYS_CHIPS=14 CLIENT_POD=1 D_TOPO=dp16 PHASES='smoke 2' \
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

## Other layouts

One v7x-16 D and two P hosts (16 scored chips), the best score near x 169: 2,101 M tok/$ at x 169.0 in one hour on
b28dcfbb9b, 0.00% errors. That is 1.21x the vLLM curve and 1.08x the SGLang curve.

```bash
K_P=2 CLIENT_POD=1 D_TOPO=dp16 PHASES='smoke 2' SYS_USERS=1984 SYS_SLOTS=32 bash scripts/dsv41_bench/cdk/pd_run.sh sys
```

32 slots fill the 192-row decode step (six rows a request). 40 slots score less.

`pd_run.sh base` with no settings runs P and D on two v7x-8 at 800 users; `../probes/README.md` (Baseline) has its
numbers. The header of `pd_run.sh` lists every setting.

## CDK recipes

`register_recipes.sh` copies the two workbench recipes and the script they share to
`recipes/experimental/<name>/vllm-torchtpu-dsv41-flash/` in your cloud-devkit checkout and adds them to its
`recipes.yml`. Run it again when this directory changes.
Per-run settings never go in a recipe: pass `IMAGE=<digest>` and `TASK_TIMEOUT_S` as job variables,
and put engine settings in `../probes/p.env` (see `../probes/README.md`, Baseline).
`--cluster <name>` on `cdk job create` picks the cluster; keep P and D on the same one.
