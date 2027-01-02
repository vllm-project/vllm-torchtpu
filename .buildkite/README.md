# Buildkite pipelines

CI runs on the Kueue fleet: `bootstrap.sh` (`bootstrap.py`) uploads the
`pipeline_<lane>.yml` lanes (`cpu`, `tests`, `integration`, `perf`, `verify`),
and every step runs in a pod through `.buildkite/kubernetes/run.sh`.

## Pipeline catalog

| Pipeline | Trigger / Schedule | Suite / Env | Purpose |
| --- | --- | --- | --- |
| `vllm-torchtpu-ci` | PRs, merge queue, post-merge `main`, every-4h `CI_SUITE=perf`, daily 02:00 PT `NIGHTLY=1` | PR suites (two stages on a push that runs TPU; one stage for `/ci run` and the merge queue), `default`, `perf`, `full` | Core unit, integration, perf/eval, and model-matrix tests |
| `vllm-torchtpu-nightly` | Daily 02:00 PT (pending: once `vllm-torchtpu-nightly-image` is renamed) | `pipeline_nightly.yml` | Builds candidate `ci`/`dev`/`prod` images, triggers `vllm-torchtpu-functional` and `vllm-torchtpu-performance` with the candidate `dev` and `prod` digests, promotes the tested digests (`latest`, `nightly-YYYYMMDD`, `lkg`) when both pass |
| `vllm-torchtpu-functional` | Triggered by `vllm-torchtpu-nightly`; optional standalone schedule | `functional` (auto-selected by slug; trigger sets `CI_SUITE=functional`, `NIGHTLY=1`, `CI_IMAGE`, `CI_IMAGE_PROD`, and `KUBE_OWNS_NIGHTLY=1` for the scheduled run only) | CPU checks, test wheels, unit, integration, and verify (no perf) |
| `vllm-torchtpu-performance` | Triggered by `vllm-torchtpu-nightly`; optional standalone schedule | `performance` (auto-selected by slug; trigger sets `CI_SUITE=performance`, `NIGHTLY=1`, `CI_IMAGE`, `CI_IMAGE_PROD`) | Light and heavy perf/eval |
| `vllm-torchtpu-canary-vllm` | Daily 16:00 PT; triggered by `vllm-torchtpu-nightly` after a promotion | `vllm-canary` (auto-selected by slug) | Tests upstream vLLM `HEAD` and promotes LKG |
| `vllm-torchtpu-canary-torchtpu` | Daily 02:00 UTC; triggered by `vllm-torchtpu-nightly` after a promotion | `default` + `torch-tpu` leg (auto-selected by slug); the schedule and the nightly's trigger add `NIGHTLY=1` | Daily `torch-tpu` wheel canary |
| `vllm-torchtpu-canary-tpu-sync` | Daily + API trigger from `tpu-sync` golden workflow; triggered by `vllm-torchtpu-nightly` after a promotion | `default` + `tpu-sync` leg (auto-selected by slug) | Daily and on-demand `tpu-sync-torch` wheel canary |
| `vllm-torchtpu-release` | Scheduled `main` (nightly images) and manual `releases/vX.Y.Z` branches (TPU Release cluster) | `release/pipeline.yml` | Publishes nightly `ci`/`dev`/`prod` images on `main` and cuts official releases on `releases/vX.Y.Z` |
| `vllm-torchtpu-dev` | Manual / experimental | `bootstrap_dev.sh` | Developer sandbox |

**Wheel-canary trigger inputs and precedence:** each wheel-canary build layers a
single package leg (`torch-tpu` or `tpu-sync`). `bootstrap.py` (`bootstrap.sh`
and `bootstrap_dev.sh`) resolves, normalizes, and validates the leg once and
publishes canonical `torch-tpu` or `tpu-sync` to Buildkite meta-data
(`TORCHTPU_NIGHTLY_LEG`), which `setup_docker_env.sh` reads:

1. `TORCHTPU_NIGHTLY_LEG` (`torch-tpu` or `tpu-sync`; also accepts `torch_tpu`,
   `tpu_sync`, and `tpu-sync-torch`): explicit leg override; beats the pipeline
   slug's default leg and starts a canary build on its own (without
   `TORCHTPU_NIGHTLY=1`).
2. Pipeline slug default: `vllm-torchtpu-canary-torchtpu` selects `torch-tpu`;
   `vllm-torchtpu-canary-tpu-sync` selects `tpu-sync`.
3. `TORCH_TPU_VERSION_OVERRIDE` / `TPU_SYNC_TORCH_VERSION_OVERRIDE`: pins the
   wheel version for `torch-tpu` or `tpu-sync-torch` instead of querying the
   Artifact Registry index. Setting one without an explicit or slug leg (and
   without `TORCHTPU_NIGHTLY=1`) starts a canary build for that package's leg;
   setting both, or setting an override for the other leg, fails `bootstrap.py`
   before any steps upload.
4. `TORCHTPU_NIGHTLY=1`: legacy boolean canary flag; defaults the leg to
   `torch-tpu` when none of the inputs above selects a leg.

**Wheel canaries over the LKG image:** with `BASE_IMAGE_OVERRIDE=<image>`,
`setup_docker_env.sh` layers the leg's wheel over that image instead of this
commit's own `dev` image, so a failure points at the bumped wheel alone. It is
meant for the qualified LKG image,
`us-central1-docker.pkg.dev/cloud-ullm-inference-ci-cd/vllm-torchtpu/vllm-torchtpu-dev:lkg`,
once `vllm-torchtpu-nightly` publishes it (pending). The build has to be of the
commit the image was built from (its `org.opencontainers.image.revision`
label), so the pipeline files and the image's code agree; otherwise it fails
before building anything. A tag is pinned to its digest first, and the build is
annotated with the pinned image. It refuses a build with no wheel leg, one that
also sets `CI_IMAGE`, or one that asks for a vLLM other than the image's pinned
one (`VLLM_COMMIT_HASH_OVERRIDE`). The `-prod` image (a `NIGHTLY=1` canary
builds it) stays per-commit.

**Migration:** a build on the pre-rename `vllm-torchtpu-integration` pipeline,
or with `CI_SUITE=integration`, fails with an error naming
`vllm-torchtpu-canary-vllm` / `vllm-canary`. `vllm-torchtpu-torchtpu-nightly`
was replaced by `vllm-torchtpu-canary-torchtpu` and
`vllm-torchtpu-canary-tpu-sync`. `vllm-torchtpu-ci` is unchanged.
`.buildkite/release/ci_gate.py` gates releases on either a passing
`vllm-torchtpu-functional` build with a v7x nightly unit-test step plus a
passing `vllm-torchtpu-performance` build with a v7x heavy perf step (what the
`vllm-torchtpu-nightly` aggregator triggers; v7x light perf runs of
`vllm-torchtpu-performance` are skipped), or a `NIGHTLY=1`
`vllm-torchtpu-ci` build with both; see `.buildkite/release/README.md`. The
gate reads each step's own GitHub status, so `vllm-torchtpu-functional` and
`vllm-torchtpu-performance` need **Create a status for each job** turned on in
their Buildkite GitHub settings, as `vllm-torchtpu-ci` has; without it a green
pair fails the gate. `vllm-torchtpu-functional`, `vllm-torchtpu-performance`
and `vllm-torchtpu-nightly` are not created in Buildkite yet.
`vllm-torchtpu-nightly-image` (`pipeline_nightly_image.yml`) runs alongside
`vllm-torchtpu-release` until the nightly-image cut-over in
`.buildkite/release/README.md` completes and the pipeline is renamed to
`vllm-torchtpu-nightly` (`pipeline_nightly.yml`).

## Lanes, labels, and scheduling

`pipeline_cpu.yml` runs the full `pyrefly` type check and unmarked unit tests in
`tests/` in CPU pods (with `JAX_PLATFORMS=cpu` so JAX does not look for a TPU).
`pipeline_tests.yml` runs tests marked `tpu_test` (or `multichip`) on TPU v7x
slices (1x1x1 and 2x2x1). PR steps exclude `nightly` tests; nightly steps
include them. The CPU and TPU unit-test steps use the CI image built by
`pipeline_build.yml`.

The tests under `tests/models/<model>/experimental/` (the Experimental tier,
owned by its model-folder owners) are left out of the "Unit Tests - CPU",
"Unit Tests - General" and "Unit Tests - Multichip" steps, PR and nightly
alike, and run in steps of their own: "Unit Tests - Experimental Models - CPU",
"Unit Tests - Experimental Models" and "Unit Tests - Experimental
Multichip", each in a (PR) and a (Nightly) version. These experimental
model-folder steps are `soft_fail`: a failure shows in the build but does not
fail it, so it does not block other PRs. `nightly_report.sh` leaves them out
of the steps a verified commit pair needs passed. Tests in other
`experimental/` directories, such as `tests/kernels/experimental/` or
`tests/experimental/`, are shared tests and stay in the blocking steps.
The experimental CPU (PR) step runs in 12 shards with `split-by-example: true`
(matching `Unit Tests - CPU (PR)` so PRs touching experimental models don't
wait ~40–48 minutes on 3 shards), and the single-chip TPU step runs in one,
since its ~170 cases take about 40 minutes of pytest in total. The experimental
CPU (Nightly) step runs in 12 shards with `split-by-example: true` so `bktec`
can split `megakernel/test_wholestep.py` (72 `nightly` cases, ~210 minutes
unsplit) across shards alongside the ~238 minutes of other experimental CPU
tests; it keeps `timeout_in_minutes: 300` as headroom while per-example timings
seed.

`bootstrap.py` sets `CI_EXPERIMENTAL_MODEL_TESTS` to `1` or `0` on every
build, and the `if` of the experimental model-folder (PR) steps reads it at
upload, so they go up only when it is `1`. It is `0` for a PR push, a `/ci
run` or `/ci precheck` build (judged by its PR's changes), a merge-queue build
or a post-merge commit build whose changes touch no file under
`src/vllm_torchtpu/models/*/experimental/` or `tests/models/*/experimental/`
(`select_pr_tests.is_experimental_model_file`) and neither
`pipeline_cpu.yml` nor `pipeline_tests.yml`, which define the steps. A build
whose changes `bootstrap.py` cannot read (a failed diff, a scheduled or canary
build) and a nightly build get `1`. A value set on the build or pipeline is
overwritten. The (Nightly) steps run on every nightly build.

On a PR push that runs TPU, `bootstrap.py` uploads stage 0 (`pipeline_build.yml`, `pipeline_cpu.yml` and
`pipeline_build_wheels.yml`) followed by a `wait` and an `upload-stages` step that
uploads the TPU lanes (`tests`, `integration`, `verify`, plus `perf` with
`run-perf-eval` or `run-full-ci`) only after every stage-0 step (the image
builds, the CPU checks and the test wheels) passes. A `/ci run` or merge-queue
build uploads all of its lanes in one stage (below).

A build tied to a PR stops early: a push, `/ci run`, `/ci precheck` and a
merge-queue build. As soon as one step fails, Buildkite cancels its other
steps, running or still waiting (`cancel_on_build_failing`), and each unit-test
shard stops at its first failing test (`pytest -x`). So they show the first
failure, not all of them. These builds run every test instead:

- a build not tied to a PR (post-merge, scheduled, release, canary);
- a nightly-suite build, PR-tied or not (`run-full-ci`, `/ci run nightly-suite`,
  `/ci merge nightly-suite`). It exists to show every nightly failure, and
  `main`'s nightly often has failures of its own. The nightly model and feature
  steps, which `upload_models_and_features.sh` uploads at run time, have no
  fail-fast in any build;
- a build that names `tpu-all` or `tpu-v6e`, since its v6e steps do not pass
  yet.

Retrying a failed stage-0 step in Buildkite releases the `wait` once the retry
passes and runs the uploader step. On a two-stage PR push that stops early,
that is not enough: the failure also cancelled the other steps, and the `wait`
does not run past a cancelled step. Rebuild it instead (push again, or
**Rebuild** in Buildkite).

The `oncall-fix` label raises job and Kueue workload
priority without changing the suite. A `NIGHTLY=1` build on `main` runs at the
pre-merge job priority and in the fleet's `nightly` Kueue class, so its steps
queue level with pull requests, in order of age. The torch-tpu and tpu-sync
canaries and a `NIGHTLY=1` build off `main` stay unclassed, at the lowest job
priority.

`pipeline_build_wheels.yml` builds the `vllm-torchtpu-core` and `vllm-torchtpu`
wheels (and the `vllm-torchtpu` sdist) from the build's commit with the
release's scripts, on the `cpu_64_core` agents that build the CI image, and
checks that the two wheels resolve together (`release/check_wheels.sh`). Its
last step (`release/smoke_test_wheels.sh`) then installs them into a new venv
in a v7x TPU pod, serves Qwen3-0.6B from it and checks that every request
completes; the pod runs the CI image, so the step waits for the image build.
Both steps take the wheels from the build's artifacts. The smoke test is the
one TPU step of stage 0, kept in this lane so the wheel steps stay one chain.
It checks the wheels ahead of a release, so it runs only where a release is
checked (`runs_wheel_smoke_test` in `bootstrap.py`):

- on a build of `main` or of a release branch or tag, and in the merge queue
  of a release branch;
- on a build that runs the nightly suite (`NIGHTLY=1`, or the `nightly-suite`
  extra, which the `run-full-ci` label sets), whatever its branch:
  `release/ci_gate.py` accepts such a build for a release;
- on a build that promotes the vLLM pin (the `vllm-canary` suite).

No other PR, `/ci run` or merge-queue build runs it, and no build without TPU
lanes or without this lane does.

vLLM is built at the ref the CI image is built from: the `pyproject.toml` pin,
unless the build uses another vLLM (upstream HEAD in the
`vllm-torchtpu-canary-vllm` pipeline, or `VLLM_COMMIT_HASH_OVERRIDE`). The lane
runs beside the image build in every suite but `perf` and `performance`. No step of another lane
depends on it. On a build with two stages the TPU lanes still go up only after
every stage-0 step passes, this lane included; on a one-stage build a failed
wheel step fails the build and holds back no TPU step, and a one-stage build
that stops early (a merge-queue or `/ci run` build without the nightly suite)
cancels the TPU steps already running. In the
`vllm-torchtpu-canary-vllm` pipeline the LKG promotion runs after a `wait`, so
it needs this lane to pass too. The files are artifacts of the build and are
uploaded nowhere else: their version, `0.0.0+g<commit>`, is a local version,
which PyPI rejects.

By default, the TPU steps of the `tests`, `integration` and `perf` lanes run
only on TPU v7x. A build picks other chips with one of these extras in
`CI_EXTRAS` (set it in the Buildkite UI or API, alone or with another extra,
e.g. `CI_EXTRAS=perf-eval,tpu-all`):

| `CI_EXTRAS` | The TPU steps of those lanes run on |
|---|---|
| neither extra | v7x |
| `tpu-all` | v6e and v7x, each step twice, side by side (except the steps v6e cannot run, below) |
| `tpu-v6e` | v6e alone, not alongside v7x |

A build names one of the two at most. `tpu-v6e` is refused on a build that
runs the nightly report (`NIGHTLY=1` or a tag), which waits on the v7x
steps. A merge-queue, release or vLLM-canary build refuses either one, since a
failing v6e step would block the merge, the release or the LKG promotion. A
build that sets `KUBE_SHAPE_SINGLE` or `KUBE_SHAPE_MULTI` is rejected: the
generation brings its shapes.

The v6e steps do not pass yet, and they are not `soft_fail`, so a build that
runs them is expected to fail. No build has to set either extra. Use them on a
manual build to see where v6e stands.

These extras choose the chips for the `tests`, `integration` and `perf` lanes
only. A build with
`NIGHTLY=1` also runs the nightly model and feature tests for both chips (the
"TPU v6e nightly Tests" and "TPU v7x nightly Tests" groups) and the nightly
report, whatever `CI_EXTRAS` is set to.

In the Buildkite UI, the name of each TPU step of those lanes starts with the
chip it runs on (`v6e ...` or `v7x ...`).

A TPU step in `pipeline_tests.yml`, `pipeline_integration.yml` or
`pipeline_perf.yml` is written once, with no generation in its `label` or
`key`. For each generation, `bootstrap.py` reads the file through
`buildkite-agent pipeline upload --dry-run`, puts the generation's name (`v6e`,
`v7x`) before every label and group name, and the name and an underscore
(`v6e_`, `v7x_`) before every key the file defines (and before a `depends_on`
that names one), then uploads the result. If that fails, the upload fails; a
file never goes up unstamped. A step outside the file that waits on one of its
steps names the prefixed key, as the nightly report in `pipeline_verify.yml`
does. A new generation is an entry in `tpu_generations.py` (`TpuGeneration`)
and no change to a step.

The one thing a new step may need: if it can only run on v7x, give it its
file's v7x-only `if` (`*v7x_only` or `*nightly_v7x_only` in
`pipeline_integration.yml`; `*v7x_only` or `*heavy_v7x_only` in
`pipeline_perf.yml`), so v6e's upload leaves it out.

The sharded steps of `pipeline_cpu.yml` and `pipeline_tests.yml` report to one
Test Engine suite, `tpu-ci`. Each step sets a distinct `location-prefix`
(`cpu-pr/`, `cpu-nightly/`, and `${TPU_GENERATION}/<lane>/` such as
`v7x/general-pr/`, `v7x/llm-pr/`, and `v7x/multichip-pr/`), so the suite records each lane's
and generation's test durations under its own paths (`v7x/general-pr/tests/...`,
`cpu-pr/tests/...`) and bktec balances every step's shards on its own
durations. A new generation gets its prefix from `TPU_GENERATION`. Only
canonical `main` and `main` merge-queue builds (`vllm-torchtpu-ci` with no
overrides/canaries, and `vllm-torchtpu-functional` on `main` with no
canary/commit/version overrides) upload results to `tpu-ci`; all other builds
(PRs, vLLM/TorchTPU canaries, dev, and override builds) receive
`upload-results: false` in their `tests` plugin config so `bktec` still splits
shards without polluting flakiness or duration stats.

The `integration` and `perf` lanes go up the same way as `tests`, once per
generation in `TPU_GENERATION_FILES`: their eight-core steps take a v6e 2x4
slice where v7x's take a 2x2x1, and each upload fills in the generation's
`TPU_ACCELERATOR_TYPE`.

`pipeline_perf.yml` holds the perf/eval
steps. Post-merge builds do not run them, and PR builds run them only when the
PR has the `run-perf-eval` label (or `run-full-ci`, which sets `NIGHTLY=1` and
runs the full nightly suite across every lane: `cpu`, `tests`, `integration`,
`perf` and `verify`); adding either label to a PR that already has
`ready` starts a build that includes them. The 02:00 PT nightly and release
builds (`releases/vX.Y.Z` branches and release tags) select the `full` suite with
`NIGHTLY=1` and run all of them across every lane. Between nightlies, schedules on
`vllm-torchtpu-ci` that set `CI_SUITE=perf` run the perf lane alone; without
`NIGHTLY` that is only the light steps. The schedules keep clear of
the hours the nightly's perf steps take. The `vllm-torchtpu-canary-vllm`
pipeline also runs the lane, because its LKG promotion waits on two of its
steps.

The perf lane's light steps (the general suites and `qwen3-0.6b-tp1`) always
run with it. Its heavy steps (multi-hour models, multi-host, P/D) run only when
`bootstrap.py` sets `HEAVY_PERF=1`, which it substitutes into the YAML before
upload. It is not a build setting: the suite decides it, else it follows
`NIGHTLY`, so the `full` suite and the `run-full-ci` label run them, and
`CI_SUITE=perf` runs them only with `NIGHTLY=1`. `CI_SUITE=functional`
(`vllm-torchtpu-functional`) runs the non-perf lanes (`build`, `cpu`,
`build_wheels`, `tests`, `integration`, `verify`) with `NIGHTLY=1` so light
perf is not duplicated alongside `CI_SUITE=performance`
(`vllm-torchtpu-performance`), which runs `build` and `perf` (light and heavy).
Either way, by
pipeline or by `CI_SUITE`, those two test the branch as it stands (a
`[skip ci]` or docs-only last commit doesn't skip them) and run at the nightly
class on `main`.

A PR labeled `skip-tpu-ci` (it still needs `ready`) uploads only the `cpu` lane,
the image build and the test wheels (skipping every TPU lane), so what runs is
the image build, the type check, the CPU unit tests and the wheel build and
check. The post-merge build of such a PR does the same: `bootstrap.py` reads
the merged PR's labels from GitHub (ignoring `run-perf-eval` and `run-full-ci`
post-merge). On a PR,
the suite labels `skip-tpu-ci`, `run-perf-eval`, and `run-full-ci` are mutually
exclusive (`bootstrap.py` fails the build if more than one is set; `ready` and
`oncall-fix` are orthogonal).

`bootstrap.py` resolves marker eligibility once from `BuildContext` and
publishes `main` to Buildkite meta-data (`CI_IMAGE_MARKER_PREFIX`), mirroring
`TORCHTPU_NIGHTLY_LEG`. In `vllm-torchtpu-ci`,
`.buildkite/scripts/setup_docker_env.sh` reads `CI_IMAGE_MARKER_PREFIX` and
aliases the pushed or reused base CI image (`<commit>-<vllm><suffix>`, where
`<suffix>` is empty for `dev` or `-prod` for `prod`) to
`main-<commit>-<vllm><suffix>` on `main` builds (non-PR, non-`/ci`,
non-merge-queue, non-tag, non-canary, full 40-character lowercase hex commit
SHA matching `org.opencontainers.image.revision` and verified as an ancestor of
`origin/main` when present, and no `CI_IMAGE` or `VLLM_COMMIT_HASH_OVERRIDE`
overrides). The external outbound-only uBench evaluation poller triggered via
`.github/workflows/ubench-eval.yml`
([#4450](https://github.com/vllm-project/vllm-torchtpu/pull/4450)) reads these
tags. For a `ref_type=main` run with `target_ref=<sha>`, the poller queries
tags matching `main-<sha>*` in the `vllm-torchtpu-ci` Artifact Registry
repository and resolves the matching tag to its immutable `@sha256` digest.

Marker publication skips re-tagging when the marker tag already exists unless
`CI_IMAGE_REBUILD=1` rebuilds the base image (in which case the marker tag is
updated to the rebuilt image digest). It leaves `CI_IMAGE_TAG*` metadata
unchanged and is advisory (a tagging failure logs a warning without failing the
build).

GitHub merge-queue builds (`BUILDKITE_MERGE_QUEUE_BASE_BRANCH`) and `/ci run`
builds (`CI_RUN_TPU=1`, with optional `CI_EXTRAS=perf-eval,nightly-suite`) use
the same PR suites. A merge-queue or `/ci run` build runs all of its suite's
lanes in one stage, as a post-merge build does, so the TPU lanes start with the
CPU checks instead of after them: someone asked for these TPU results, a push
already ran the CPU checks, the queue's check timeout (360 minutes at most)
covers the whole build, and a build that stops early (above) still ends at the
first CPU failure. Only a PR push that runs TPU keeps the CPU gate, since
pushes are frequent and often broken.
Merge-queue builds run at `post-merge` priority
(11, uncapped), read optional `perf-eval`, `nightly-suite`, or `precheck-only`
extras from the PR's `/ci merge` bot marker bound to the PR head SHA (and
fail if they can't read it), and always run the `pr+nightly-suite` gate on
`releases/vX.Y.Z` branches. `/ci precheck` builds (`CI_PRECHECK=1`) and PR
pushes when `CI_PR_PUSH_CPU_ONLY=1` (except PRs targeting `releases/vX.Y.Z`,
which keep running TPU on push while off the merge queue) select `pr+cpu-only`
(stage 0 only, no TPU).
Merge-queue and `/ci` builds ignore PR labels. Once `CI_PR_PUSH_CPU_ONLY=1`,
PR pushes and post-merge builds ignore them too.

Merge-queue builds, and after cutover PR and `/ci` builds, also run `pre-commit`
on the checkout (`pipeline_precommit.yml`, a `cpu` step next to the image build;
docs-only changes run only it). The Buildkite status then covers the static
checks, so the required checks can be Buildkite and `DCO` alone. Those are apps
that report however a PR entered the queue, whereas a GitHub Actions check
doesn't run when the `/ci` workflow's own token enqueued the PR.

Releases and nightly images are published by the `vllm-torchtpu-release`
pipeline in the TPU Release cluster; [`release/README.md`](https://github.com/vllm-project/vllm-torchtpu/blob/main/.buildkite/release/README.md)
has how to cut a release. Its nightly step runs
`scripts/publish_nightly_images.sh` on `main`, pushing the `ci`, `dev` and
`prod` images to GAR as `nightly-YYYYMMDD` and `latest`, and the `dev` image to
Docker Hub ([`vllm/vllm-torchtpu`](https://hub.docker.com/r/vllm/vllm-torchtpu/tags))
as `nightly-YYYYMMDD-<commit>-<vllm>` and `nightly`. A `soft_fail`
follow-up step (`scripts/publish_nightly_experimental_gar.sh`) layers the
experimental `rvllm` binary onto the nightly `dev` image and pushes
`vllm-torchtpu-dev-experimental` to GAR only (`nightly-YYYYMMDD` and `latest`).
A release publishes the
`prod` image as `vX.Y.Z`, and `latest` if the approver chooses (see
`docs/getting_started/docker.md`). `pipeline_nightly_image.yml` is the same
nightly step for the `vllm-torchtpu-nightly-image` pipeline, which runs until
it is renamed to `vllm-torchtpu-nightly` (below).

`vllm-torchtpu-nightly` (`pipeline_nightly.yml`) publishes only images that
passed. Its settings step refuses a commit that `main` doesn't have, since the
images it builds reach Docker Hub (the release pipeline's step does the same,
see `release/README.md`):

```yaml
steps:
  - label: ":pipeline: Upload the nightly pipeline"
    branches: "main"
    command: |
      if [ "$$(git rev-parse --is-shallow-repository)" = true ]; then
        git fetch --quiet --unshallow origin
      fi
      git fetch --quiet origin "+refs/heads/main:refs/remotes/origin/main"
      git merge-base --is-ancestor HEAD origin/main || {
        echo "Refusing $${BUILDKITE_COMMIT}: it is not on main."
        exit 1
      }
      buildkite-agent pipeline upload .buildkite/pipeline_nightly.yml
```

`scripts/build_candidate_images.sh` builds the `ci`, `dev` and `prod` images of
the commit once (`main` only), checks that `prod` imports
`vllm_torchtpu`, pushes them to GAR as `candidate-<date>-<commit>-<build>`
(with the commit and vLLM ref as OCI labels), and uploads
`pipeline_nightly_qualify.yml` with the `dev` and `prod` digests. That triggers
`vllm-torchtpu-functional` and `vllm-torchtpu-performance` at the same commit
with `CI_IMAGE=<dev digest>` and `CI_IMAGE_PROD=<prod digest>`, so neither
rebuilds them, and the prod serve smoke test runs on the prod digest that gets
promoted. Only the scheduled build sets `KUBE_OWNS_NIGHTLY=1` on the functional
build, so a build started by hand never commits the support matrices. `scripts/annotate_nightly_failures.py`
annotates the nightly build with a link to every failed job of either child
(it needs a read_builds API token in the `NIGHTLY_READ_BUILDS_TOKEN` secret).

When both pass, `scripts/promote_nightly_images.sh` copies the tested digests,
one promotion at a time, to `latest`, `nightly-YYYYMMDD` and, last, `lkg` in
GAR (`vllm-torchtpu-dev:lkg` last of all). It skips a commit older than the
current `lkg` (read from that image's commit label). Only when it promoted does
it upload `pipeline_nightly_publish.yml`, which:
- triggers `vllm-torchtpu-release` to copy the `dev` digest to Docker Hub as
  `nightly` and `nightly-YYYYMMDD-<commit>-<vllm>`
  (`release/promote_nightly_dockerhub.sh`), since only the release queue can
  read the Docker Hub token. `PUBLISH_DOCKERHUB=0` skips it; the destination
  is always `vllm/vllm-torchtpu`, so a CI build can't point the release token
  elsewhere;
- builds the experimental `rvllm` image from the promoted `dev` digest;
- triggers the vLLM canary at the promoted commit (it builds its own image
  with upstream vLLM `HEAD`, so it takes no base image), with
  `LKG_PROMOTE_ENABLED=false`: a pin pushed on top of `origin/main` would land
  on merges this canary did not test;
- triggers the torch-tpu and tpu-sync canaries at the promoted commit with
  `BASE_IMAGE_OVERRIDE` set to that digest, so their pipeline files and base
  image agree (the torch-tpu one with `NIGHTLY=1`, as its schedule runs it);
- refreshes the failure summary.

Once `vllm-torchtpu-nightly` is live it should be the only nightly. The
rename makes `vllm-torchtpu-nightly-image`'s `main` schedule the new nightly's
(set it to 02:00 PT). At the same time, turn off the `main` nightly schedule of
`vllm-torchtpu-release` (it pushes untested images over the qualified ones)
and the 02:00 PT `NIGHTLY=1` schedule of `vllm-torchtpu-ci` (it also runs
the nightly suites and, with `KUBE_OWNS_NIGHTLY=1`, pushes the support
matrices). Turn off the daily schedules of `vllm-torchtpu-canary-vllm`,
`vllm-torchtpu-canary-torchtpu` and `vllm-torchtpu-canary-tpu-sync` too, since
the nightly now triggers all three after each promotion; otherwise their TPU
time doubles. (tpu-sync's API trigger from the `tpu-sync` golden workflow
stays. A night that doesn't promote runs no canary; start one by hand if
needed.)

Each nightly, release, and CI image built from a full 40-character commit SHA
(`setup_docker_env.sh`) carries the commit it was built from in the
`org.opencontainers.image.revision` label, which maps a tag that names no
commit, such as a GAR `nightly-YYYYMMDD`, to one and lets CI tooling verify the
full commit SHA from the manifest. An image built before the label was added (or
a CI image built from a short or non-SHA ref) has none: that covers tags pushed
earlier, and releases from branches cut earlier, since a release branch runs the
tooling it was cut with. Read the label without pulling the image (an image
without it prints nothing):

```bash
docker buildx imagetools inspect <image>:<tag> \
  --format '{{ index .Image.Config.Labels "org.opencontainers.image.revision" }}'
```

Unit tests run on CPU by default. For a test file that requires a single-host
TPU, add `pytestmark = pytest.mark.tpu_test` after its imports (or
`pytestmark = pytest.mark.multichip` for tests requiring a multi-chip slice).
Use `@pytest.mark.tpu_test` for individual TPU tests in mixed files. Module
imports must work on CPU because pytest collects tests before applying marker
filters. Mocks that use `torch.tpu` must supply that object on CPU hosts. Tests
that take the `device` fixture also need `tpu_test`: `--use-tpu` defaults to on,
so the fixture asks for `torch.device("tpu")` and fails on a CPU host.

`nightly` only decides whether a test runs on PRs; it says nothing about
hardware. A nightly test that needs a TPU still carries `tpu_test` or
`multichip`, otherwise the CPU nightly step collects it and it fails there.

Run the default CPU unit tests locally with the project's test dependencies installed:

```bash
JAX_PLATFORMS=cpu pytest tests/ -m "not tpu_test and not multichip and not nightly"
```

## Diff-aware test selection

On a plain PR build, `bootstrap.py` works out which of the PR TPU steps the
change needs and can skip the rest. `scripts/select_pr_tests.py` makes the
choice from the PR's changed files, using the rules in `ci_paths.yaml`:

- `selectable_steps`: the PR TPU steps it may skip. Every other step runs,
  except the experimental model-folder steps, which `bootstrap.py` leaves out
  when `CI_EXPERIMENTAL_MODEL_TESTS=0` (no experimental model-folder change).
- An integration script listed under `integration_scripts` needs only the
  steps that run it.
- A docs file (`select_pr_tests.DOCS_RE`, the same pattern that makes
  `bootstrap.py` skip CI for a docs-only change) or a path under `cpu_only`
  needs no TPU step.
- A test file under `tests/` needs the PR unit-test steps that collect it
  (`unit_tests_general_pr` and `unit_tests_multichip_pr`; shared-engine E2E
  files under `tests/entrypoints/llm/`,
  `tests/models/qwen4_exp/test_qwen4_exp_tiny_e2e.py`, and
  `tests/models/qwen4_exp/test_qwen4_exp_mtp_tiny_e2e.py` map to
  `unit_tests_llm_pr` and `unit_tests_multichip_pr`;
  `test_speculative_decoding.py` maps to its own two steps). A test file under
  `tests/models/<model>/experimental/` needs no selectable step: those steps
  leave it out, and the experimental model-folder steps that run it are not
  selectable. A test module that other tests import from needs the full build.
- Any other file, an empty diff, or a selector error runs every step.

Skipped steps still show in the build, with a "Diff-aware selection" skip
reason. Each selecting build writes its decision to the `diff-aware` build
meta-data as JSON: `mode` (`on` or `shadow`, the one this build used),
`split` (whether the 50/50 split picked it), `files` (how many changed),
`rules` (which rules matched), `full_build_file` (the first file that needed
every step, if any), `would_skip` (the steps the change does not need) and
`skipped` (the steps this build skips: `would_skip` in `on` mode, none
otherwise). Every stage's upload reads `skipped` from there. When anything
would be skipped, the build also gets an info annotation. To see what a branch
would skip, run `python3 .buildkite/scripts/select_pr_tests.py --base origin/main`.

The `CI_DIFF_AWARE_MODE` pipeline variable picks the mode:

| `CI_DIFF_AWARE_MODE` | What a PR build does |
|---|---|
| `split` (the default: also when unset or empty) | The 50/50 trial: an even PR number runs as `on`, an odd one (or a build with no PR number) as `shadow` |
| `shadow` | Records what it would skip, skips nothing |
| `on` | Skips the steps the change does not need |
| `off` (also any value that is not a mode, with a warning) | Does not run the selector |

PR builds and `/ci run` builds of the plain PR suite select. Merge-queue,
post-merge, nightly, release and `run-full-ci` builds, any build with
`NIGHTLY=1`, and a build that tests another vLLM commit
(`VLLM_COMMIT_HASH_OVERRIDE`) or a canary wheel skip no selectable step. The
experimental model-folder (PR) steps follow `CI_EXPERIMENTAL_MODEL_TESTS` on
every build (see "Lanes, labels, and scheduling").
Post-merge and Nightly therefore catch a change whose needed step was
skipped. The variable is temporary: once the split has run with no misses (no
skipped step whose change then broke Nightly or post-merge), `on` becomes the
default and the variable is removed.

### Recording which code each step runs

The rules above can only route test, script and CI files; any source change
runs every step. To route source changes too, steps can record which
`vllm_torchtpu` and `tests/` functions they run. With `CI_DIFF_AWARE_RECORD=1`
(forwarded into the pod, off by default), `kubernetes/run.sh` sources
`scripts/diff_aware/record_env.sh` before the step's command. That installs
`scripts/diff_aware/fnrec.py`, a function recorder adapted from
vllm-project/ci-infra. Each Python process of the pod, subprocesses
included, starts recording at its first `vllm_torchtpu` import. From then on
it records each `vllm_torchtpu` and `tests/` function the process enters and
the lines of them that run (each once per process), plus which installed
packages it entered. A process that never imports `vllm_torchtpu` records
nothing, and `tests/` code that runs before that import (such as
`conftest.py` module-level code) is not recorded; changes under `tests/` are
routed by the rules above instead. Recordings land under
`diff_aware_recordings/fnrec/<step key>/<parallel job>/` and are uploaded as
build artifacts after the step; a failed upload only warns. Just before each
upload, `record_env.sh` lists the folder's recordings and other non-empty
files in `manifest.<retry>.<host>.<pid>.<random>.txt` (`<retry>` is
`BUILDKITE_RETRY_COUNT`), so the map builder can tell a complete upload from
one that stopped part-way. `ARTIFACTS_DIR` is left alone. A pod without
`buildkite-agent` (the prod image), or one where the recorder cannot be
installed, runs the step unrecorded. For multi-pod JobSet steps launched
through `kubernetes/run_multihost.sh`, the two-replica GPC, P/D disagg, and
Ray manifests record in `kubernetes/single_host_engine.sh` and
`kubernetes/multihost_entry.sh`: each pod writes under
`diff_aware_recordings/fnrec/<step key>/<parallel job>/<pod>/` (its role
name, else its short hostname, or `host-<index>` on a Ray slice) so peers do
not collide on artifact paths, and traps `SIGTERM` so peer pods torn down once
the head succeeds still upload their recordings. The recorder writes each
record as it happens, so a torn-down pod's recording keeps everything it ran;
only its `#end` line, which marks a clean exit, is missing. The other
multi-pod manifests (`--backend mp` / `mp_multihost_entry.sh`, `k3_1p1d.sh`,
`disagg_engine.sh`) do not record.

Bootstrap sets the variable on every step of the `tests` and `integration`
lanes of a Nightly of main: the scheduled `NIGHTLY=1` build and a
`functional` build (`bootstrap.records_diff_aware`). It goes on each step's
own `env`, after the lane file is parsed, so no other lane gets it: never
`perf`, whose numbers recording would skew. Pull-request-like builds, vLLM
canaries, builds of another branch and builds that test another vLLM commit
(`VLLM_COMMIT_HASH_OVERRIDE`) are not recorded. If the steps cannot be edited
the lane goes up unrecorded, with a warning. Nightly runs the `*_nightly`
unit-test steps, which run the same test files as the PR steps with more
markers, and the same integration steps as PRs, so their recordings cover
what the PR steps run.

The recorder only sees code Python actually runs. Code inside a
`torch.compile` region is traced by Dynamo, not run, so it leaves no record:
the model forward runs under `torch.compile(backend="tpu", fullgraph=True)`
(`compilation/decorators.py`), and the layer code an integration step runs
compiled is missing from its recording, even when a unit test that runs the
same code eagerly records it. Compile-only code goes unseen the same way when
the compile cache is warm: a process that loads its graphs from the cache
never runs the `compilation/` code that compiles and saves them. The step →
code map (below) holds only what ran, so the selector that reads it must
treat code that can run inside a compiled region, and compile-only code, as
unseen: a change to it never allows a skip, unless a later change also
records what Dynamo traces.

### Building the step → code map

`scripts/diff_aware/build_map.py` folds one build's recordings into one map
(stdlib only). The map lists every step that recorded, under its TPU generation
and by the PR step it stands for: a `*_nightly` step is its `*_pr` step when
`pipeline_tests.yml` has one, and keeps its own key otherwise. For each it
holds every `vllm_torchtpu` and `tests/` function any of its processes
entered, by path in the repo, and the step's health. A step is `thin`, and may
only ever say "run", when its outcome was not `passed` or is unknown, a
parallel job (counted from the recordings' `BUILDKITE_PARALLEL_JOB_COUNT`) or
a pod is missing, a pod that uploaded files recorded no function of this
repo, it recorded no functions, none of its processes exited cleanly, the
recorder did not start in a process (an `#error` file, or one with no
`#start` header) or lost records (`errors=` above 0), a recorded function
maps to no file in this repo (fnrec writes only package and `tests/`
functions, so such a line means lost or misread data), a job or pod folder's
upload is incomplete (it has no manifest, a file a manifest lists never
arrived, or a retry whose recordings are there left no manifest; files no
manifest lists are fine, since processes may still write during an upload),
a pytest process that selected tests left no recording of its own (matched by
pid within its folder), a pytest session was collected but never finished, or
its pytest sessions passed no test. A pod counts only once one of its
processes recorded a function of this repo, and a parallel job only once it
did or its pytest session finished cleanly (no errors, exit status 0 or 5)
having selected no test: every pod writes `pytest.installed` when the
recorder is installed, so a directory alone proves nothing, and pods are
known only from the folders they uploaded, so a missing pod shows only
against the other pods or jobs. A recording without `#end` still counts:
across a Nightly about a quarter of recording files lack it, and in some
healthy steps most do, because those processes are killed rather than
exiting. No build records a `*_nightly` step and its `*_pr` twin
together (their `if`s are opposites); if one ever did, they would share one
thin row: the union of their functions, with a `health` holding only each
step's own health under `by_step` and the `thin` reasons.

The map is one JSON object: `version` (`MAP_VERSION`, raised when the format
changes), `commit`, `build` (the Buildkite pipeline slug, build number and
URL), and `generations`, which maps a TPU generation (`""` for none) to PR
step names, each with a row: `functions` (repo path to the sorted function
names), `health` (the counts and `thin` reasons above), `healthy` and
`recorded_as` (the recorded step keys).

Nothing reads the map yet; Milestone 3's selector will. To build one from a
build's recordings by hand, download its `diff_aware_recordings/**/*`
artifacts into a directory and run
`python3 .buildkite/scripts/diff_aware/build_map.py <dir> --commit <sha>
--outcomes <file>`, where the file maps each recorded step key, generation
prefix included, to its outcome (`{"v7x_unit_tests_general_nightly":
"passed"}`, not the PR step name a row is listed under); without it every
step's outcome is unknown, so every row is thin.

#### Publishing the map from a Nightly

Once the recorded steps of a Nightly of main have ended, whatever their
outcome, a `cpu` step builds the map: `scripts/diff_aware/publish_map.sh`
downloads the recordings and runs `build_map.py`. `bootstrap.py` adds that
step when it turns recording on (`diff_aware_map_step`) in a build with
`NIGHTLY=1`, where every `build.env("NIGHTLY")` is substituted, and it waits
on exactly the steps it set `CI_DIFF_AWARE_RECORD=1` on that will run: a step
whose `if` is then plainly false (the `*_pr` unit-test steps) is left out, so
the step never waits on one Buildkite drops. A retried uploader that skips
lanes it already sent up reads their recording step keys back from meta-data,
so the map still waits on all of them; if it cannot read them, it adds no map
step. The step is `soft_fail`, so a problem shows on the build without failing
it. It does add to the build's run time: in the nightly,
`promote_nightly_images` waits for the whole functional build
(`qualify_functional` in `pipeline_nightly_qualify.yml`), so the map step's
run time, any wait for another build's map step in its `concurrency_group`,
and a retry after a lost agent delay promotion whenever the functional build
ends after the performance one. It starts only once the last recorded step
has ended. `publish_map.sh` gets 25 minutes (`timeout`), so a hung run ends
as an ordinary failure before the step's 30-minute timeout; a lost agent
retries, a timed-out or cancelled job does not.

The map goes up as the build artifact `diff_aware_map.json` and is copied to
`gs://tpu-commons-ci/diff-aware/maps/<commit>.json`, then to `latest.json` in
the same directory. `latest.json` only ever names a commit on main (a build
made by hand with branch `main` and another commit publishes only
`<commit>.json`). The step leaves `latest.json` alone when it already names
a newer commit (a retried old Nightly), as `scripts/promote_nightly_images.sh`
does for `lkg`: only a missing `latest.json` counts as none, any other failure
to read it fails the step, and map steps run one at a time across builds (a
`concurrency_group`, `eager`: whichever is ready first).
