// q38pb-publish: one Qwen3.8-2.4T v7 prefill Pareto point, measured by a q38pb-prefill job, published as one
// CDK job so `cdk dash` can chart it (the pattern of lib/gpu-target.libsonnet: one job is one point, because
// result-updater keys its payload by job id).
//
//   cdk job create q38pb-publish POINT=<key> -t <series tag> -l 900 --active-deadline-seconds 600
//
// Nothing is measured here. The points come from q38pb-points.json beside this file, written by
// analysis/mk_points.py (docs/qwen38-prefill-baseline in vllm-torchtpu, branch yinlin/q38-max-baseline)
// from the measurement jobs' RESULT lines; each payload names its source job and arm under provenance.
// The q38pb-points.json committed next to this file holds the 16 published dashboard points.
//
// As in gpu-target.libsonnet, the concurrency travels as metrics.concurrency: result-updater reads
// metrics.max_concurrency, metrics.conc or a -c<N> tail on bench as a concurrency and files the result
// under c<N>.metrics.<name>, which no chart can span.

local cdk = import 'cdk.common';
local data = import 'q38pb-points.json';

local key = cdk.var('POINT', '');

local point =
  if key == '' then
    error 'POINT=<key> is required. q38pb-points.json holds: %s' % std.join(', ', std.objectFields(data.points))
  else if !std.objectHas(data.points, key) then
    error 'no point %s in q38pb-points.json. It holds: %s' % [key, std.join(', ', std.objectFields(data.points))]
  else data.points[key];

local metrics = point.metrics;
assert std.objectHas(metrics, 'concurrency') : 'a point needs metrics.concurrency';
assert !std.objectHas(metrics, 'conc') && !std.objectHas(metrics, 'max_concurrency') :
  'publish the level as metrics.concurrency, not conc / max_concurrency (result-updater would wrap it)';

local payload = {
  exit_code: 0,
  bench: point.bench,
  metrics: metrics,
  provenance: point.provenance,
};

local script = |||
  set -uo pipefail
  echo "Qwen3.8-2.4T v7 prefill point %(key)s (series %(bench)s)."
  echo "Measured by %(source)s; nothing is measured by this job."
  if ! command -v result-updater >/dev/null 2>&1; then
    echo "ERROR: result-updater is not in this image." >&2
    exit 1
  fi
  case "%(bench)s" in
    *-c[0-9]|*-c[0-9][0-9]|*-c[0-9][0-9][0-9])
      echo "ERROR: bench %(bench)s ends in -c<N>, which result-updater reads as a concurrency." >&2
      exit 1 ;;
  esac
  PAYLOAD='%(payload)s'
  echo "Publishing: ${PAYLOAD}"
  result-updater "${PAYLOAD}" || { echo "ERROR: result-updater failed" >&2; exit 1; }
||| % {
  key: key,
  bench: point.bench,
  source: '%s arm %s' % [point.provenance.source_job, point.provenance.source_arm],
  payload: std.manifestJsonMinified(payload),
};

cdk.jobSet(
  cdk.var('JOB_NAME', point.job),
  failurePolicy=cdk.neverRestart,
  jobs=[
    cdk.job(
      name='pub',
      ttlSeconds=900,
      containers=[
        cdk.container(
          name='pub',
          // The InferenceX AgentX client image carries result-updater (lib/gpu-target.libsonnet).
          image=cdk.var('IMAGE', 'us-central1-docker.pkg.dev/cloud-tpu-inference-test/vllm-tpu-rdna/inferencex-agentx:caojx-latest'),
          pullPolicy='IfNotPresent',
          script=script,
          resources={
            requests: { cpu: '250m', memory: '512Mi' },
            limits: { memory: '1Gi' },
          },
        ),
      ],
    ),
  ],
)
