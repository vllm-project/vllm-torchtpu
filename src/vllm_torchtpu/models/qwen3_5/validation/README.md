# Qwen3.5 validation entries

The production list of serving configurations that Qwen3.5 changes are
validated against, for Qwen3.5-397B-A17B-FP8 served prefill/decode
disaggregated. The tests in `tests/models/qwen3_5` check every entry against
this tree (its `envs.py`, settings, Raiden pool manifest and config hook);
nothing in the tree renders an entry into commands, so a run is launched by
hand or by a deployment ([Launching an entry](#launching-an-entry)):

- `gate-*.yaml`: the 1P1D accuracy gates, one per decode layout. Each runs
  its `arms` back to back and reports the `suite`.
- `p01-dp4tp2-4p3d-c600.yaml` and `p08-tp8-2p4d-cap8-c224.yaml`: the serving
  configurations of the two decode layouts, DP4 x TP2 and TP8 + DCP4, whose
  legs the gates run. Each is also a benchmark point of the InferenceX AgentX
  submission. `pNN` is the point's number on the published
  throughput/interactivity curve, from p01 (lowest interactivity, highest
  throughput per dollar) to p12. The rest of the name is the decode layout,
  the prefill and decode replica counts (`4p3d`: four prefill and three
  decode replicas), the decode leg's `--max-num-seqs` (`capN`) and the
  benchmark concurrency (`cN`).

The other submission points, p05, p10 and p12, run p08's legs at other
replica counts and decode batch caps. They are in
`scripts/vllm/benchmark/inferencex/qwen3.5/agentx/`, whose README describes
them.

## Reading a point entry

`record` holds the published result of the point: Mtok/$ and p90
interactivity (tokens per second per user). The record run used an earlier,
unreleased tree of this repository (the record tree), so `record` also
notes that tree's decode megakernel mode, which this tree does not have: run
the decode megakernel off here.

The AgentX points p05, p10 and p12 name `base_point: 8` and take p08's legs,
so a change to the TP8 + DCP4 legs edits p08 only.

Each leg (`prefill`, `decode`) lists:

- `replicas` and `chips_per_replica` (one tpu7x host, 8 devices, per
  replica); `chips` is their total over both legs.
- `serve_args`: the `vllm serve` arguments the record run's leg used, except
  `--block-size` and `--mamba-ssm-cache-dtype`, which keep the record's GDN
  state layout on this tree
  ([Record tree and main: the GDN state](#record-tree-and-main-the-gdn-state)).
  The TP8 decode legs also pass the KV cache size they ran with, see below.
  The prefill legs' offloading connector passes `raiden_controller_port`
  27800, the port the record tree bound: the record runs passed 47800,
  which that tree lowered by 20000 to leave Linux's default ephemeral
  port range (32768-60999). This tree does not move the port; it refuses
  to start with a controller port in the host's ephemeral range that
  the host does not reserve, so the entries pass 27800 themselves.
  `$MODEL` and `$SERVED_MODEL` are the model path and served name. The
  prefill legs name no `--scheduler-cls`: the record runs named
  PrefixAwareScheduler there, but their platform replaced it with the
  pipeline chunk scheduler for the PP > 1 leg, which is what ran. On this
  tree the platform installs that scheduler only when no class is named.
- `env`: the environment the leg set, limited to variables this package
  declares in `envs.py`. `$EXPERT_PLACEMENT_TABLE` is the path of the
  decode leg's expert placement table, which `not_yet_supported` describes.
  Per-pod wiring (ports, hosts, engine ids, cache directories) is
  deployment-specific and not recorded.
- `additional_config`: the `--additional-config` JSON for the leg. The
  `qwen3_5` section holds Qwen3.5 settings (`settings.py`); other sections
  belong to shared subsystems.

The decode legs run MTP with synthetic rejection sampling at a fixed
acceptance length of 3.39 (`--speculative-config`), the acceptance length the
benchmark fixes for this model, so the `record` numbers are at
that acceptance length. The gates use real rejection sampling and report the
real acceptance length.

The record tree's environment variables are being turned into settings,
rules or `additional_config` options change by change, and each change that
turns one that the points use into a setting or section updates the entries.
A value that this tree cannot run yet is kept as the record run used it and
listed under `not_yet_supported`, per leg, with what it needs: a capability
this tree lacks, or a file it does not ship (p01's permutation table); the
change that adds the capability removes it from that list. The entry tests
check that this tree's `envs.py` accepts every other environment value, and
that the Raiden pool manifest each leg builds at startup accepts them: it
refuses `TPU_GDN_CONV_QK_PAIR_LAYOUT`, so both legs list that variable. A leg
run here without the listed values uses fused EP MoE v2 and main's
permutation placement, so the `record` numbers are not expected to
reproduce on this tree. The record run's TP8 + DCP4 decode legs passed no
`--kv-cache-memory-bytes`: they took their KV cache size from a budget the
record tree's config hook calibrated with fused EP MoE v3, 42,509,364,992 B
on every TP8 decode leg, as their engine logs show. Their `serve_args` pass that size,
as p01's decode leg passes its own, so an entry run keeps the measured KV
cache size whatever default the tree has. Besides `--mamba-ssm-cache-dtype`
(see below), this is the one value in `serve_args` that the record run did
not pass.

The record tree's config hook also set a 128-token prefix match unit on the
record runs' prefill legs; that tree had no GDN internal prefill checkpoints.
The entries do not pass `--prefix-match-unit` and this tree's config hook
does not set it, so a prefill leg run here keeps main's unset unit and with
it main's GDN internal prefill checkpoints, which a unit finer than the
leg's Mamba block turns off.

Two serve arguments need a capability that a tree may lack, and
`not_yet_supported` lists environment values only:

- p01's decode leg, which `gate-dp4tp2-1p1d` also runs, passes
  `--data-parallel-multi-port-external-lb`, which needs single-host
  multi-port DP (the `tpu_multiport_dp` section). This tree has the section,
  but it is opt-in: add `"tpu_multiport_dp": {"enabled": true}` to that
  leg's `--additional-config` (step 3), as
  `docs/user_guide/disaggregated_serving.md` does for this flag. Without it,
  each DP rank enters the cross-host DP rendezvous as a one-rank host, and
  the leg fails at startup with an error that names the option. On a tree
  without the section, the external-LB children pass core-indexed
  `--device-ids` and enter the same rendezvous, so the leg fails at startup
  there too: omit the flag on such a tree.
- A leg that names `--scheduler-cls` keeps the pipeline chunk scheduler off
  on a PP > 1 leg, and with it `TPU_PP_CHUNK_SLACK`, on a tree where the two
  schedulers do not compose; the prefill legs therefore name no class.

## Record tree and main: the GDN state

One KV cache block holds a request's whole GDN state, and the record tree
laid that state out differently from `main`, so two serve arguments differ
from the record jobs:

- `--mamba-ssm-cache-dtype bfloat16` on every leg. The record tree stored the
  GDN SSM state in bf16 through a rule for Qwen models only, which `main` does
  not have. `main` stores the dtype vLLM declares, and vLLM's Qwen3.5 config
  step sets it to the checkpoint's `mamba_ssm_dtype`, float32, when this flag
  is not given. The flag keeps the record's bf16 state. Against `main`'s
  default it is a precision trade-off, so the gates run it in
  `tradeoffs_on` only.
- `--block-size`: `main`'s pool keeps the conv state in float32, where the
  record tree kept it in bf16, and the platform raises a smaller
  `--block-size` to the state's size at startup. With the bf16 SSM state the
  TP1 prefill legs need 2304 tokens (2048 SSM + 256 conv), where the record
  ran 2176 (2048 + 128): the record's 2176 would run as 2304 here, or as 4352
  with the float32 SSM state; that size is the same in every KV cache
  layout. The entries run with `VLLM_KV_CACHE_LAYOUT=HND`
  ([Launching an entry](#launching-an-entry)), where a decode leg's page
  holds 512 bytes per token. p01's DP4 x TP2 decode leg passes 1280, which
  the platform raises to its state's size, 2560 tokens (2048 SSM + 512 conv),
  as in TPU runs of this leg on a tree based on `main`; the record passed
  640 there and ran 2304 with its bf16 conv state. The TP8 decode legs keep
  the record's 640, their state's size (512 + 128).

The prefill legs' `compile_sizes` (in `--compilation-config`) are kept as
the record runs used them, and they were chosen for the record's 2176-token
block: p08's are the multiples of 2176 below the 8192-token step and the
step itself, `[2176, 4352, 6528, 8192]`, and p01's list has the same four
among finer sizes. On this tree the pipeline chunk scheduler that runs the
PP8 prefill legs cuts prefill chunks at multiples of the leg's block, and
at startup the runner adds a compile size at each multiple below the step.
With the 2304-token block it adds 2304, 4608 and 6912, so p08's prefill
leg compiles seven sizes on each pipeline stage, where the record compiled
four, and p01's compiles twenty, where the record compiled seventeen. With
the float32 SSM state of the gates' `tradeoffs_off` arm the block is 4352
tokens, already one of the sizes, and nothing is added. Multiples of 2304
in place of the record's sizes would compile fewer programs, but they
would also change which step sizes each stage times at startup to fit the
scheduler's step cost model, and how far a step is padded, so they would
run these legs differently from the record runs. The entries keep the
record's sizes until that change is measured.

## Launching an entry

A point entry is one P/D deployment, launched as in
`docs/user_guide/disaggregated_serving.md` (prefill and decode engines,
proxy). Every leg sets `TPU_RAIDEN_RESHARD_IMPL=store`, so each engine hosts
its reshard store in-process and does not use
`TPU_RAIDEN_CONTROLLER_ADDRESS`:

1. For each leg, start `replicas` engines, one per TPU7x host. For a derived
   entry (an AgentX point or a gate), take its base point's leg and apply the
   entry's `replicas` and `serve_args_override`.
2. In each engine's environment, export the leg's `env` without the values
   `not_yet_supported` lists for that leg, and:
   - `VLLM_KV_CACHE_LAYOUT=HND`, as the record runs set on every leg. It is
     vLLM's variable, so the `env` (which holds only variables `envs.py`
     declares) does not list it. Without it, Raiden's Qwen3.5 admission
     refuses each TP8 + DCP4 decode leg at engine start, and each prefill
     leg, which sends head shards (`TPU_RAIDEN_DST_SHARDS` > 1), fails on
     its first transfer.
   - `TPU_RAIDEN_ADVERTISE_HOST`: the address the other engines reach this
     engine's reshard store at, which store mode requires at startup.
   - `TPU_RAIDEN_ENGINE_ID`, the engine id the deployment assigns.
3. Run `vllm serve` with the leg's `serve_args`, `$MODEL` and
   `$SERVED_MODEL` replaced, and, if the leg's `additional_config` is not
   empty, `--additional-config '<that mapping as JSON>'`. Add the sections
   that the notes above name for a serve argument (for p01's decode leg,
   `tpu_multiport_dp`) to that mapping, passing `--additional-config` for
   them when the leg's own mapping is empty. Drop the serve arguments that
   the notes above name for a tree without their capability.
4. Point the proxy at the prefill and decode engines and run the benchmark at
   the entry's `concurrency`.

A gate entry is launched the same way from its `base_point`'s legs (see
below), once per arm with that arm's `arm_serve_args_override`, and runs its
`suite`.

With `VLLM_KV_CACHE_LAYOUT=HND` (step 2), the two legs of a pair must also
run the same attention kernel page. Raiden's KV-transfer layout fingerprint
includes the page, and every transfer between legs whose pages differ is
refused ("Layout fingerprint mismatch between source and destination").
Unless a leg's `additional_config` pins its page (`tpu_kv_transfer`), vLLM
takes the largest page that the leg's attention backend offers here, 128 or
256 tokens, and that divides the leg's block. By that rule alone, the legs
of p08, `gate-tp8-dcp4-1p1d` and the AgentX points p05, p10 and p12, which
run p08's legs, would differ: the prefill leg's block (2304 tokens; 4352
with the float32 SSM state of the gate's `tradeoffs_off` arm) takes
256-token pages, and the TP8 + DCP4 decode leg's block (640 tokens; 1152
with that state) takes 128-token pages.

On this tree every entry pairs as written. The Qwen3.5 serving defaults
(`hooks.py`) pin `"tpu_kv_transfer": {"kernel_page_tokens": 128}` for a
prefill (`kv_producer`) or decode (`kv_consumer`) engine of this checkpoint
with a seq-along-lane KV cache layout, which HND is, and no prefill context
parallelism, unless its `additional_config` already has a `tpu_kv_transfer`
section. Every entry's legs qualify and every block they run is a multiple
of 128 tokens (p01's and `gate-dp4tp2-1p1d`'s decode leg runs 2560 tokens,
or 4608 with the float32 SSM state of the gate's `tradeoffs_off` arm), so
both legs of each point, and of both gates in both arms, run 128-token
pages. A leg given its own `tpu_kv_transfer` section keeps it, and then both
legs must give the same page.

## Reading a gate entry

`legs` derive from the point named in `base_point` (p01 or p08 in this
directory), with one replica each and the listed `serve_args_override`: the
decode leg replaces the point's synthetic acceptance length with real
rejection sampling. `arms` differ in `additional_config` and
in the serve arguments `arm_serve_args_override` lists for each arm, applied
over the legs': the changes that add the FP8 trade-off settings add them to
`tradeoffs_on`, and the bf16 GDN SSM state (`--mamba-ssm-cache-dtype
bfloat16`, which every point leg passes) is on in `tradeoffs_on` only.
`references` are earlier gates at the same layout (GSM8K strict-match, 1,319
samples, thinking on), with the tree each ran described in words.
