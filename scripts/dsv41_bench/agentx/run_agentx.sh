#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
#   run_agentx.sh <results-dir> [seconds]
#
# AgentX c256 on one v7x-8 with recipe_c256_v7x8.env (see README.md). It
# refuses to run on a stack other than the one the recipe was measured on,
# because a different torch-tpu or libtpu changes the memory layout and the
# kernels, and then the numbers do not reproduce. AGENTX_ALLOW_OTHER_STACK=1
# overrides the check. It writes provenance.txt (tree, stack, recipe hash)
# next to the results.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
out=${1:?usage: run_agentx.sh <results-dir> [seconds]}
mkdir -p "$out"
out=$(cd "$out" && pwd)

set -a
. "$here/recipe_c256_v7x8.env"
set +a
if [[ -n ${2:-} ]]; then
  export DSV41_AGENTX_SECONDS=$2
fi

measured="torch-tpu==0.2.0rc1 libtpu==0.0.50 jax==0.11.2"
found=$(python3 - <<'EOF'
from importlib.metadata import PackageNotFoundError, version
for name in ("torch-tpu", "libtpu", "jax"):
    try:
        print(f"{name}=={version(name)}", end=" ")
    except PackageNotFoundError:
        print(f"{name}==missing", end=" ")
EOF
)
found=${found% }
if [[ $found != "$measured" && -z ${AGENTX_ALLOW_OTHER_STACK:-} ]]; then
  echo "stack is '$found', the recipe was measured on '$measured'" >&2
  echo "use the image in README.md, or set AGENTX_ALLOW_OTHER_STACK=1" >&2
  exit 1
fi

tree=$(git -C "$root" rev-parse HEAD 2>/dev/null || echo "${BUILDKITE_COMMIT:-unknown}")
export BUILDKITE_COMMIT=${BUILDKITE_COMMIT:-$tree}
{
  echo "tree $tree"
  echo "dirty $(git -C "$root" status --porcelain 2>/dev/null | wc -l) files"
  echo "stack $found"
  echo "recipe $(sha256sum "$here/recipe_c256_v7x8.env" | cut -d' ' -f1)"
  echo "seconds $DSV41_AGENTX_SECONDS"
} > "$out/provenance.txt"

cd "$root"
exec bash .buildkite/scripts/run_dsv41_benchmark.sh decode_agentx \
  gs://cloud-devkit/ckpt/hf/deepseek-ai/DeepSeek-V4.1-Flash "$out/run"
