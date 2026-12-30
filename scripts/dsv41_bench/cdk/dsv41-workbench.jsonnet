// A v7x-8 workbench that runs task archives dropped into its output prefix, so kernel
// probes and tests skip the queue, the pod start and the dependency install:
//
//   cdk job create shyhuang-dsv41-workbench -t agent-jobs,workbench --map-dir <checkout>:slice:/workspace/vllm-torchtpu
//
// Each task is <name>.tar (tree/ = a vllm-torchtpu checkout, run.sh = the command) put in
// $CDK_OUTPUT_DIR/inbox; the pod replaces the image's editable tree with tree/, runs run.sh
// with OUT=$CDK_OUTPUT_DIR/outbox/<name>, and writes log and rc there. JAX's compile cache
// stays in the pod across tasks. torch_tpu's executable cache (run.py's
// DSV41_BENCH_COMPILE_CACHE_DIR, on disk) also outlives the pod: compile_cache.sh restores it
// from GCS at start and adds new entries after each task. The pod exits after
// IDLE_MIN minutes without a task.
//
// Variables: IDLE_MIN (default 40), TASK_TIMEOUT_S (default 3600), IMAGE, CC_CAP_GB (default 96: two trees passed 32, and a cleared cache costs a start 11 to 14 min).

local cdk = import 'cdk.common';

local image = cdk.var('IMAGE', 'us-central1-docker.pkg.dev/cloud-ullm-inference-ci-cd/vllm-torchtpu-ci/vllm-torchtpu:12265418edc66d63704a0575fa17b45b6b7f4bfc-v0.31.1rc0');
local idle = cdk.var('IDLE_MIN', '40');
local taskTimeout = cdk.var('TASK_TIMEOUT_S', '3600');
local ccCap = cdk.var('CC_CAP_GB', '96');
// Pod memory (limit = request): 900Gi fits every v7x node; shared-capacity nodes allow ~935Gi.
local mem = cdk.var('MEM', '900Gi');
local ccPrefix = 'gs://cloud-devkit/compile-cache/v2/users/%s/%s' % [cdk.user, cdk.recipeName];

local script = (importstr 'compile_cache.sh') + |||
  set -uo pipefail
  : "${CDK_OUTPUT_DIR:=/cdk-outputs}"
  cd /workspace/vllm-torchtpu
  timeout 300 apt-get update -qq && timeout 300 apt-get install -y -qq libibverbs1 >/dev/null
  uv pip install --system -q pytest  # deps (tpu-sync-torch) come from the image
  export JAX_COMPILATION_CACHE_DIR=/tmp/jax-cache PYTHONUNBUFFERED=1 TMPDIR=/dev/shm
  export DSV41_BENCH_COMPILE_CACHE_DIR=/tmp/dsv41-compile-cache
  cc_init "$CC_PREFIX" 2x2x1 0 >> "$CDK_OUTPUT_DIR/tasks.log" 2>&1
  inbox="$CDK_OUTPUT_DIR/inbox" outbox="$CDK_OUTPUT_DIR/outbox"
  mkdir -p "$inbox" "$outbox"
  date -u +%FT%TZ > "$CDK_OUTPUT_DIR/ready"
  idle=0
  # wb release drops inbox/release: the pod exits at once instead of idling IDLE_MIN.
  while [ "$idle" -lt $((IDLE_MIN * 60)) ] && [ ! -e "$inbox/release" ]; do
    task="$(ls "$inbox"/*.tar 2>/dev/null | head -1)"
    if [ -z "$task" ]; then sleep 5; idle=$((idle + 5)); continue; fi
    name="$(basename "$task" .tar)"
    out="$outbox/$name"; mkdir -p "$out"
    cp "$task" "/tmp/$name.tar" && rm -f "$task"
    rm -rf /work && mkdir -p /work && tar -xf "/tmp/$name.tar" -C /work
    rm -rf /workspace/vllm-torchtpu/src /workspace/vllm-torchtpu/scripts /workspace/vllm-torchtpu/tests
    cp -a /work/tree/. /workspace/vllm-torchtpu/
    cc_prune >> "$CDK_OUTPUT_DIR/tasks.log" 2>&1
    echo "$(date -u +%FT%TZ) start $name" | tee -a "$CDK_OUTPUT_DIR/tasks.log"
    (cd /workspace/vllm-torchtpu && OUT="$out" exec timeout --kill-after=60 "$TASK_TIMEOUT_S" bash /work/run.sh) > "/tmp/$name.log" 2>&1 &
    body=$!
    # wb cancel <task> drops inbox/<task>.cancel; the next check stops the task.
    while kill -0 "$body" 2>/dev/null; do
      [ -e "$inbox/$name.cancel" ] && kill -TERM "$body"
      sleep 10
    done &
    watcher=$!
    wait "$body"; rc=$?
    kill "$watcher" 2>/dev/null
    cc_upload >> "$CDK_OUTPUT_DIR/tasks.log" 2>&1
    cp "/tmp/$name.log" "$out/log"; echo "$rc" > "$out/rc"
    echo "$(date -u +%FT%TZ) done $name rc=$rc" | tee -a "$CDK_OUTPUT_DIR/tasks.log"
    idle=0
  done
  echo "$(date -u +%FT%TZ) released or idle for $IDLE_MIN min; exiting" | tee -a "$CDK_OUTPUT_DIR/tasks.log"
|||;

local server = cdk.container('server', image, script,
  env={ IDLE_MIN: idle, TASK_TIMEOUT_S: taskTimeout, IMAGE: image, CC_CAP_GB: ccCap, CC_PREFIX: ccPrefix },
  resources={
    limits: { 'google.com/tpu': 4, memory: mem, cpu: '200' },
    requests: { 'google.com/tpu': 4, memory: mem, cpu: '32' },
  },
  volumeMounts=[{ name: 'dshm', mountPath: '/dev/shm' }],
  pullPolicy='IfNotPresent');

cdk.jobSet('dsv41-workbench',
  failurePolicy=cdk.neverRestart,
  jobs=[cdk.job('slice', [server], replicas=1,
    podSpec=cdk.tpuNodeSelector('tpu7x', '2x2x1') + { terminationGracePeriodSeconds: 60 },
    volumes=[{ name: 'dshm', emptyDir: { medium: 'Memory' } }])])
