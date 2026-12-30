// A v7x-16 (two hosts) DP16 decode workbench: it holds the slice and runs each task archive
// dropped into the job's shared inbox, so an iteration pays its server start and measurement,
// not a queue wait, a pod start and an install:
//
//   cdk job create shyhuang-dsv41-workbench-dp16 -t agent-jobs,workbench-dp16
//
// A task is <name>.tar in gs://cloud-devkit/jobs/<id>/inbox (seen at /cdk-outputs/inbox):
// tree/ = a vllm-torchtpu checkout, optional env = K=V lines exported before the run, optional
// run.sh = the command. Both pods take tasks in name order and run run.sh (with OUT, and
// DSV41_HEAD_ADDRESS / DSV41_HOST_RANK) or else the tree's decode_dp16 benchmark as the
// server-steps recipe does, into $CDK_OUTPUT_DIR/outbox/<name> (rc and log there). torch_tpu's
// executable cache (run.py's DSV41_BENCH_COMPILE_CACHE_DIR, on disk) persists across tasks and
// pods: compile_cache.sh restores each host's copy from GCS at start and adds new entries after
// each task (a failed task still leaves only whole, content-keyed entries). vLLM's dynamo cache stays per launch. Pods exit after IDLE_MIN
// minutes without a task. Driver: cdk-tpu/scripts/wb16.
//
// Variables: IDLE_MIN (default 30), TASK_TIMEOUT_S (default 2700), IMAGE, WEIGHTS_URI,
// CC_CAP_GB (default 96: two trees passed 32, and a cleared cache costs a start 11 to 14 min).

local cdk = import 'cdk.common';

local image = cdk.var('IMAGE', 'us-central1-docker.pkg.dev/cloud-ullm-inference-ci-cd/vllm-torchtpu-ci/vllm-torchtpu:12265418edc66d63704a0575fa17b45b6b7f4bfc-v0.31.1rc0');
local idle = cdk.var('IDLE_MIN', '30');
local taskTimeout = cdk.var('TASK_TIMEOUT_S', '2700');
local weights = cdk.var('WEIGHTS_URI', 'gs://cloud-devkit/ckpt/hf/deepseek-ai/DeepSeek-V4.1-Flash');
local ccCap = cdk.var('CC_CAP_GB', '96');
// Pod memory (limit = request): 900Gi fits every v7x node; shared-capacity nodes allow ~935Gi.
local mem = cdk.var('MEM', '900Gi');
local ccPrefix = 'gs://cloud-devkit/compile-cache/v2/users/%s/%s' % [cdk.user, cdk.recipeName];

local fieldEnv(path) = { valueFrom: { fieldRef: { fieldPath: path } } };

local script = (importstr 'compile_cache.sh') + |||
  set -uo pipefail
  : "${CDK_OUTPUT_DIR:=/cdk-outputs}"
  export VLLM_HOST_IP="$POD_IP" JOB_COMPLETION_INDEX="$JOBSET_JOB_INDEX"
  export HEAD_HOST="${JS_NAME}-slice-0-0.${JS_NAME}"
  timeout 300 apt-get update -qq && timeout 300 apt-get install -y -qq libibverbs1 >/dev/null
  export DSV41_BENCH_COMPILE_CACHE_DIR=/tmp/dsv41-compile-cache
  cc_init "$CC_PREFIX" 2x2x2 "$JOBSET_JOB_INDEX" >> "$CDK_OUTPUT_DIR/tasks.log" 2>&1
  inbox=/cdk-outputs/inbox outbox="$CDK_OUTPUT_DIR/outbox" done_dir=/cdk-outputs/done
  mkdir -p "$inbox" "$outbox" "$done_dir"
  date -u +%FT%TZ > "$CDK_OUTPUT_DIR/ready"
  idle=0
  # wb16 release drops inbox/release: both pods exit at once instead of idling IDLE_MIN.
  while [ "$idle" -lt $((IDLE_MIN * 60)) ] && [ ! -e "$inbox/release" ]; do
    task=""
    for t in $(ls "$inbox"/*.tar 2>/dev/null | sort); do
      [ -e "${t%.tar}.cancel" ] && continue
      [ -e "$done_dir/$(basename "$t" .tar)" ] || { task="$t"; break; }
    done
    if [ -z "$task" ]; then sleep 10; idle=$((idle + 10)); continue; fi
    name="$(basename "$task" .tar)" out="$outbox/$name"
    port=$((18000 + $(printf %s "$name" | cksum | cut -d" " -f1) % 2000))
    mkdir -p "$out"
    rm -rf "/work/$name" && mkdir -p "/work/$name" && tar -xf "$task" -C "/work/$name"
    # Copy into the image's tree: /workspace itself is not writable in every image (a removed
    # tree could not be replaced by a link there, and the task ran in an empty directory).
    rm -rf /workspace/vllm-torchtpu/src /workspace/vllm-torchtpu/scripts /workspace/vllm-torchtpu/tests
    cp -a "/work/$name/tree/." /workspace/vllm-torchtpu/
    cc_prune >> "$CDK_OUTPUT_DIR/tasks.log" 2>&1
    echo "$(date -u +%FT%TZ) start $name port=$port" | tee -a "$CDK_OUTPUT_DIR/tasks.log"
    (
      set -a; [ -f "/work/$name/env" ] && . "/work/$name/env"; set +a
      cd /workspace/vllm-torchtpu
      [ -f .source_commit ] && export BUILDKITE_COMMIT="$(cat .source_commit)"
      : "${BUILDKITE_COMMIT:=$name}"; export BUILDKITE_COMMIT
      source .buildkite/kubernetes/multihost_lib.sh
      pod_setup
      head_ip="$(resolve "$HEAD_HOST" 600)" || exit 1
      export DSV41_HEAD_ADDRESS="$head_ip" DSV41_HOST_RANK="$JOBSET_JOB_INDEX"
      if [ -f "/work/$name/run.sh" ]; then
        OUT="$out" exec timeout --kill-after=60 "$TASK_TIMEOUT_S" bash "/work/$name/run.sh"
      fi
      bench=(bash .buildkite/scripts/run_dsv41_benchmark.sh decode_dp16 "$WEIGHTS_URI" "$out/run")
      coordinator=(python3 scripts/dsv41_bench/server_steps/coordinate_multihost.py)
      if [ "$JOBSET_JOB_INDEX" = 0 ]; then
        exec timeout --kill-after=60 "$TASK_TIMEOUT_S" "${coordinator[@]}" head --results "$out/run" --port "$port" -- "${bench[@]}"
      else
        exec timeout --kill-after=60 "$TASK_TIMEOUT_S" "${coordinator[@]}" worker --results "$out/run" --head "$head_ip" --port "$port" -- "${bench[@]}"
      fi
    ) > "/tmp/$name.log" 2>&1 &
    body=$!
    # A partial log reaches the outbox every minute, so a hung task still leaves evidence.
    # wb16 cancel <task> drops inbox/<task>.cancel; the next check stops the task.
    while kill -0 "$body" 2>/dev/null; do
      cp "/tmp/$name.log" "$out/log"
      [ -e "$inbox/$name.cancel" ] && kill -TERM "$body"
      sleep 30
    done &
    copier=$!
    wait "$body"; rc=$?
    kill "$copier" 2>/dev/null
    # A timed-out task leaves engine and worker processes holding the TPUs and ports
    # (11-24: the next two tasks failed on a busy /dev/vfio). Kill every process except
    # PID 1, this shell and the log copier, then wait until no process holds a TPU device.
    self=$$
    for pid in $(ps -eo pid= | tr -d " "); do
      case "$pid" in 1|"$self"|"$copier") continue ;; esac
      kill -9 "$pid" 2>/dev/null
    done
    busy=1
    for _ in $(seq 60); do
      busy=0
      ls -l /proc/[0-9]*/fd/ 2>/dev/null | grep -q "/dev/vfio/[0-9]" && busy=1
      [ "$busy" = 0 ] && break
      sleep 2
    done
    echo "$(date -u +%FT%TZ) cleanup tpu_busy=$busy" >> "$CDK_OUTPUT_DIR/tasks.log"
    cp "/tmp/$name.log" "$out/log"; echo "$rc" > "$out/rc"
    cc_upload >> "$CDK_OUTPUT_DIR/tasks.log" 2>&1
    # The head marks the task done for both pods once it has finished.
    [ "$JOBSET_JOB_INDEX" = 0 ] && echo "$rc" > "$done_dir/$name"
    echo "$(date -u +%FT%TZ) done $name rc=$rc" | tee -a "$CDK_OUTPUT_DIR/tasks.log"
    idle=0
    # The worker waits for the head's done mark so both pods move to the next task together.
    if [ "$JOBSET_JOB_INDEX" != 0 ]; then
      for _ in $(seq 120); do [ -e "$done_dir/$name" ] && break; sleep 5; done
    fi
  done
  echo "$(date -u +%FT%TZ) released or idle for $IDLE_MIN min; exiting" | tee -a "$CDK_OUTPUT_DIR/tasks.log"
|||;

local server = cdk.container('server', image, script,
  env=cdk.jobSetNameEnv + cdk.megascaleOff + {
    IDLE_MIN: idle,
    TASK_TIMEOUT_S: taskTimeout,
    WEIGHTS_URI: weights,
    IMAGE: image,
    CC_CAP_GB: ccCap,
    CC_PREFIX: ccPrefix,
    DSV41_PROFILE: '0',
    JOBSET_JOB_INDEX: fieldEnv("metadata.labels['jobset.sigs.k8s.io/job-index']"),
    POD_NAMESPACE: fieldEnv('metadata.namespace'),
    POD_IP: fieldEnv('status.podIP'),
    TMPDIR: '/dev/shm',
    RAY_TMPDIR: '/tmp',
    VLLM_ENGINE_READY_TIMEOUT_S: '7200',
    PYTHONUNBUFFERED: '1',
  },
  resources={
    limits: { 'google.com/tpu': 4, memory: mem, cpu: '200' },
    requests: { 'google.com/tpu': 4, memory: mem, cpu: '32' },
  },
  volumeMounts=[{ name: 'dshm', mountPath: '/dev/shm' }],
  pullPolicy='IfNotPresent') + {
  securityContext: { capabilities: { add: ['SYS_PTRACE'] } },
};

cdk.jobSet('dsv41-workbench-dp16',
  failurePolicy=cdk.neverRestart,
  network={ enableDNSHostnames: true },
  jobs=[cdk.job('slice', [server], replicas=2,
    podSpec=cdk.tpuNodeSelector('tpu7x', '2x2x2') + { terminationGracePeriodSeconds: 180 },
    volumes=[{ name: 'dshm', emptyDir: { medium: 'Memory' } }])])
