# vllm-torchtpu-release

One Buildkite pipeline publishes everything vllm-torchtpu ships: the nightly
images, and each release's Docker image and two wheels (`vllm-torchtpu-core`
and the combined `vllm-torchtpu`). It runs only in the **TPU Release** cluster,
on the `release-vllm-torchtpu` queue. That queue's VM runs as its own service
account (`ci-release`), refuses jobs from any other pipeline, and is the only
agent that can read the Docker Hub token or mint a PyPI token. Once the
cut-over below is done, no CI agent can.

The pipeline's settings upload [`pipeline.yml`](pipeline.yml) from the build's
own checkout, and only for builds of `main` and `releases/v*`. A release branch
runs the release tooling (this directory and `.buildkite/scripts`) it was cut
with; a tooling fix a release needs goes to main and is cherry-picked to the
branch, or committed to the branch directly for one-off debugging.

## Cut a release

1. Get a full CI run of the release commit. It has to pass; the release
   checks. Either counts: a build on each of the
   **vllm-torchtpu-functional** and **vllm-torchtpu-performance** pipelines;
   or a **vllm-torchtpu-ci** build of `releases/vX.Y.Z` with `NIGHTLY=1` and
   no `CI_SUITE`. A **vllm-torchtpu-nightly** run triggers the pair, but it
   runs on `main` only, so it counts only for a commit of `main`.
2. Start a **New Build** of **vllm-torchtpu-release** on `releases/vX.Y.Z`, at
   that commit. For a pre-release set `RELEASE_VERSION=vX.Y.Zrc1`.
3. The build then, without anyone's help:
   - **preflight**: settles the version (branch or `RELEASE_VERSION`), checks
     the checked-out commit's statuses on GitHub (`ci_gate.py`: one of the
     runs above passed, with the required nightly steps on TPU v7x), and
     checks PyPI doesn't have the version yet;
   - **builds once**: the ci, dev and prod images, staged in GAR as
     `vllm-torchtpu-<target>:<version>` and `:<date>-<version>`, and both
     wheels;
   - **checks**: the wheels resolve together from pypi.org for CPython 3.12
     on x86_64 Linux.
4. **Approve** the publish block. It asks whether to move `latest` (never for a
   pre-release) and whether an existing Docker Hub tag may be replaced.
5. The build publishes what it built and checked:
   - the staged prod image, copied by digest to Docker Hub as
     `vllm/vllm-torchtpu:vX.Y.Z` (and `latest` if chosen);
   - `vllm-torchtpu-core`, then `vllm-torchtpu`, to PyPI with Trusted
     Publishing (`.buildkite/scripts/publish_wheel.sh`);
   - then checks, without credentials, that an anonymous pull of the tag is the
     staged digest and that `vllm-torchtpu==X.Y.Z` resolves from pypi.org.

Build env knobs, for when something is broken and you know why:

| Env | Effect |
|---|---|
| `RELEASE_VERSION=vX.Y.Zrc1` | publish a pre-release under that version |
| `RELEASE_SKIP_CI_GATE=1` | don't check CI (annotated as a warning) |
| `RELEASE_APPROVER_TEAMS=a,b` | only these Buildkite teams can approve |

## Nightly images

A schedule on `main` runs the `nightly_images` step:
`.buildkite/scripts/publish_nightly_images.sh` pushes the ci, dev and prod
images to GAR and the dev image to Docker Hub as `nightly`. A `soft_fail`
follow-up step (`publish_nightly_experimental_gar`) then runs
`.buildkite/scripts/publish_nightly_experimental_gar.sh` to push
`vllm-torchtpu-dev-experimental` (the nightly dev image with `rvllm`) to GAR
only (`nightly-YYYYMMDD` and `latest`).

## Pipeline settings (Buildkite, made by hand)

- Cluster **TPU Release**; repository
  `git@github.com:vllm-project/vllm-torchtpu.git` (the VM checks out with the
  cluster's `VLLM_TORCHTPU_DEPLOY_KEY`).
- GitHub: no builds on push or pull request (manual and scheduled only).
- Schedule: `main`, daily, for the nightly images.
- Steps:

  ```yaml
  steps:
    - label: ":pipeline: Upload the release pipeline"
      branches: "main releases/v*"
      agents:
        queue: release-vllm-torchtpu
      # Only a commit already on its branch. vllm-torchtpu-nightly's trigger
      # names its own commit, and this step uploads the pipeline file from it,
      # so without this check unmerged code could run here with the Docker Hub
      # token and the PyPI publisher identity. ($$ keeps Buildkite from
      # interpolating at upload.)
      command: |
        if [ "$$(git rev-parse --is-shallow-repository)" = true ]; then
          git fetch --quiet --unshallow origin
        fi
        git fetch --quiet origin "+refs/heads/$${BUILDKITE_BRANCH}:refs/remotes/origin/$${BUILDKITE_BRANCH}"
        git merge-base --is-ancestor HEAD "origin/$${BUILDKITE_BRANCH}" || {
          echo "Refusing $${BUILDKITE_COMMIT}: it is not on $${BUILDKITE_BRANCH}."
          exit 1
        }
        buildkite-agent pipeline upload .buildkite/release/pipeline.yml
  ```

  After saving, check it both ways: a hand-started build of `main` HEAD
  uploads, and a build with branch `main` and a commit not on `main` fails
  this step.

## One-time setup outside this repo

- ci-infra: the pipeline's ID in `allowed_pipeline_ids` of
  `ci_release_vllm_torchtpu` (`release_agents.tf`), so the release VM accepts
  its jobs.
- Buildkite: the TPU Release cluster secrets `DOCKERHUB_TOKEN_VLLM_TORCHTPU`
  and `VLLM_TORCHTPU_DEPLOY_KEY` readable by this pipeline.
- PyPI: a Google Trusted Publisher for
  `ci-release@cloud-ullm-inference-ci-cd.iam.gserviceaccount.com` on both
  `vllm-torchtpu-core` and `vllm-torchtpu`.
- GCS: read access for
  `ci-release@cloud-ullm-inference-ci-cd.iam.gserviceaccount.com` on
  `gs://tpu-commons-ci` so `publish_nightly_experimental_gar` can fetch the
  experimental `rvllm` binary.
- Buildkite: a `pipeline.trigger_build.pipeline` rule so `vllm-torchtpu-nightly`,
  in another cluster, can trigger this pipeline for `nightly_dockerhub`.
  Pipelines in different clusters can't trigger each other without one, and
  the rule replaces the user permission checks, so limit it to `main` on both
  sides. The settings step above then refuses a commit `main` doesn't have,
  `promote_nightly_dockerhub.sh` refuses a `NIGHTLY_COMMIT` other than that
  commit, and `vllm-torchtpu-nightly`'s own settings step refuses an off-`main`
  commit, so its images come from `main` code (see `.buildkite/README.md`):

  ```json
  {
    "rule": "pipeline.trigger_build.pipeline",
    "value": {
      "source_pipeline": "vllm-torchtpu-nightly",
      "target_pipeline": "vllm-torchtpu-release",
      "conditions": [
        "source.build.branch == 'main'",
        "target.trigger.branch == 'main'"
      ]
    }
  }
  ```

  Check it with one hand-started nightly before the cut-over.

## Cut-over from vllm-torchtpu-nightly-image

Until this is done both pipelines run, and the old one still holds a Docker
Hub token in the CI cluster (it no longer publishes releases). Both nightly steps
push the same tags (`nightly-YYYYMMDD` and `latest` in GAR, `nightly` on
Docker Hub), so while both are scheduled on `main` the tags point at
whichever finished last. To compare them, give the new pipeline's schedule
a scratch GAR (`NIGHTLY_REGISTRY`) with `PUBLISH_DOCKERHUB=0`, or schedule only
one.

1. Add the `main` nightly schedule to vllm-torchtpu-release.
2. Once its nightlies match the old pipeline's, disable the old pipeline's
   `main` schedule (re-enable it at 02:00 PT when the pipeline is renamed to
   `vllm-torchtpu-nightly`). Before the rename, move its `glm-agentx` schedule to a
   pipeline that uploads `pipeline_nightly_image.yml` (that branch has its own
   copy of the nightly script, which pushes to GAR only), or drop it: the
   renamed pipeline uploads only on `main`, so the schedule would start empty
   builds that pass.
3. Delete the Docker Hub token from the CI cluster. `vllm-torchtpu-nightly`
   doesn't need it there: it promotes to GAR and triggers this pipeline's
   `nightly_dockerhub` step (`promote_nightly_dockerhub.sh`) on the release
   queue for Docker Hub.

When `vllm-torchtpu-nightly` goes live it becomes the only writer of `latest`,
`nightly-YYYYMMDD` and Docker Hub `nightly`, so disable the `main` nightly
schedule here (and the 02:00 PT `NIGHTLY=1` schedule of `vllm-torchtpu-ci`)
at the same time; the renamed pipeline's `main` schedule becomes the new
nightly's. A build that vllm-torchtpu-nightly triggers
(`NIGHTLY_DOCKERHUB_IMAGE` set) runs only `nightly_dockerhub`.
