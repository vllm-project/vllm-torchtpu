#!/bin/bash
# Register the two workbench recipes of this directory in a Cloud DevKit checkout, as <name>-dsv41-workbench
# and <name>-dsv41-workbench-dp16. Run it once, and again after this directory changes:
#
#   bash scripts/dsv41_bench/cdk/register_recipes.sh <cloud-devkit checkout> <name>
set -euo pipefail
cdk=${1:?usage: register_recipes.sh <cloud-devkit checkout> <name>} name=${2:?usage: register_recipes.sh <cloud-devkit checkout> <name>}
[[ -f $cdk/recipes.yml ]] || { echo "$cdk/recipes.yml not found: give the cloud-devkit checkout your cdk uses" >&2; exit 2; }
dir=recipes/experimental/$name/vllm-torchtpu-dsv41-flash
mkdir -p "$cdk/$dir"
for r in dsv41-workbench dsv41-workbench-dp16; do
  cp "$(dirname "$0")/$r.jsonnet" "$cdk/$dir/"
  grep -qF "\"$name-$r\"" "$cdk/recipes.yml" || printf '\n- name: "%s"\n  owner: "%s"\n  description: "%s"\n  k8s_file: "%s"\n' \
    "$name-$r" "$name" "DeepSeek-V4.1 PD workbench: runs task archives" "$dir/$r.jsonnet" >> "$cdk/recipes.yml"
done
cp "$(dirname "$0")/compile_cache.sh" "$cdk/$dir/"  # both recipes import it
echo "export RECIPE=$name-dsv41-workbench"
