# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# shellcheck shell=bash

# Shared by the vllm-torchtpu-release steps and the CI image scripts
# (publish_nightly_images.sh, setup_docker_env.sh). Sourced, not run.

# Our GAR. Assigned, not read from the environment, so a triggering build
# can't rename it; the overridable settings below default to it.
VLLM_TORCHTPU_GAR="us-central1-docker.pkg.dev/cloud-ullm-inference-ci-cd/vllm-torchtpu"
# Where the staged images go before anyone approves, and where approved images
# are copied to. GAR is internal; Docker Hub is what users pull.
RELEASE_GAR="${RELEASE_GAR:-${VLLM_TORCHTPU_GAR}}"
RELEASE_DOCKERHUB_REPO="${RELEASE_DOCKERHUB_REPO:-vllm/vllm-torchtpu}"
RELEASE_DOCKERHUB_USERNAME="${RELEASE_DOCKERHUB_USERNAME:-vllm}"

# Normalized X.Y.Z public PEP 440 version: PyPI rejects local (+...) parts,
# and setuptools normalizes away leading zeros.
_N="(0|[1-9][0-9]*)"
RELEASE_BRANCH_REGEX="^releases/v(${_N}\.${_N}\.${_N})$"
# Keep in sync with _RELEASE_TAG_RE in .buildkite/scripts/bootstrap.py and
# .buildkite/pipeline_verify.yml.
# shellcheck disable=SC2034 # Used by callers that source lib.sh.
RELEASE_TAG_REGEX='^v?[0-9]+(\.[a-zA-Z0-9]+)*([a-zA-Z]+[0-9]*)?$'
PEP440_PUBLIC_REGEX="^${_N}\.${_N}\.${_N}((a|b|rc)${_N})?(\.post${_N})?(\.dev${_N})?$"

die() {
    echo "ERROR: $*" >&2
    exit 1
}

# The full SHA of the commit the checkout at <repo_root> holds, which is what
# its images are built from. BUILDKITE_COMMIT is the fallback for a checkout
# without git metadata, and is not trusted first because it can read "HEAD"
# when a build is created without a commit. git is asked only when the
# checkout has its own .git: otherwise it would climb into an enclosing
# repository and report that one's HEAD.
image_revision() {
    local repo_root="$1" revision=""
    if [[ -e "${repo_root}/.git" ]]; then
        revision="$(git -C "${repo_root}" rev-parse HEAD 2>/dev/null || true)"
    fi
    if [[ ! "${revision}" =~ ^[0-9a-f]{40}$ ]]; then
        revision="${BUILDKITE_COMMIT:-}"
    fi
    [[ "${revision}" =~ ^[0-9a-f]{40}$ ]] \
        || die "cannot tell which commit the images are built from: no git HEAD in ${repo_root} and BUILDKITE_COMMIT='${BUILDKITE_COMMIT:-}' is not a full commit SHA."
    echo "${revision}"
}

# Look up Buildkite meta-data <key>. Prints the stored value and returns 0 when
# the key is set, returns 100 when nothing is stored, and dies on any other
# agent failure.
_read_release_metadata() {
    local key="$1" rc=0
    buildkite-agent meta-data exists "${key}" || rc=$?
    case "${rc}" in
        0)
            buildkite-agent meta-data get "${key}" \
                || die "could not read meta-data ${key}."
            ;;
        100) return 100 ;;
        *) die "could not read meta-data ${key} (exit ${rc})." ;;
    esac
}

# The commit the image build checks against preflight.sh: the one preflight
# gated on CI and stored in meta-data. Only build_images.sh checks this today;
# the wheel build steps still use their own checkouts. A checkout at <repo_root>
# holding another commit fails here, before any image is built. Running a step
# standalone, with nothing stored, uses the checkout's commit.
release_revision() {
    local repo_root="$1" checkout gated rc=0
    # errexit is off inside the caller's $(...), so a failure is passed on by hand.
    checkout="$(image_revision "${repo_root}")" || exit 1
    gated="$(_read_release_metadata release-revision)" || rc=$?
    case "${rc}" in
        0)
            [[ "${checkout}" == "${gated}" ]] \
                || die "this step's checkout is at ${checkout}, but preflight gated the release on ${gated}."
            ;;
        100) ;;
        *) exit "${rc}" ;;
    esac
    echo "${checkout}"
}

# The label that records the commit an image was built from.
IMAGE_REVISION_KEY="org.opencontainers.image.revision"

# The `docker build --label` value that records <revision> on an image.
image_revision_label() {
    echo "${IMAGE_REVISION_KEY}=$1"
}

is_valid_release_version() {
    [[ "$1" =~ ${PEP440_PUBLIC_REGEX} ]]
}

# A pre-release never moves latest on Docker Hub.
is_prerelease() {
    [[ "$1" =~ (a|b|rc|dev)[0-9]+ ]]
}

# Resolve and validate the release version from RELEASE_VERSION (an rc, e.g.
# v0.30.0rc1) if set, else from BUILDKITE_BRANCH (releases/vX.Y.Z -> X.Y.Z).
resolve_release_version() {
    local version source
    if [[ -n "${RELEASE_VERSION:-}" ]]; then
        version="${RELEASE_VERSION#v}"
        source="RELEASE_VERSION=${RELEASE_VERSION}"
    else
        [[ "${BUILDKITE_BRANCH:-}" =~ ${RELEASE_BRANCH_REGEX} ]] \
            || die "not a release branch: '${BUILDKITE_BRANCH:-}'."
        version="${BASH_REMATCH[1]}"
        source="branch ${BUILDKITE_BRANCH}"
    fi
    is_valid_release_version "${version}" \
        || die "version '${version}' from ${source} is not a public PEP 440 version."
    echo "Release version: ${version} (from ${source})" >&2
    echo "${version}"
}

# The version every step of the build agrees on, set once by preflight.sh
# (or resolved on the spot when running a step standalone).
release_version() {
    local rc=0
    # Any other failure has already exited in _read_release_metadata.
    _read_release_metadata release-version || rc=$?
    case "${rc}" in
        0) ;;
        100) resolve_release_version ;;
    esac
}

# Fail if <project>==<version> is already on PyPI (or <index_base>).
check_not_published() {
    local project="$1" version="$2" index_base="${3:-https://pypi.org}"
    local url="${index_base%/}/pypi/${project}/${version}/json" code
    code="$(curl -sL -o /dev/null -w '%{http_code}' --max-time 30 "${url}")" \
        || die "could not reach ${url}."
    case "${code}" in
        404) echo "${project} ${version}: not on ${index_base%/} yet" ;;
        200) die "${project} ${version} is already on ${index_base%/}; a release can't replace it." ;;
        *) die "${index_base%/} answered ${code} for ${project} ${version}." ;;
    esac
}

# Install uv into <dir> and print its binary path.
install_uv() {
    local dir="$1"
    curl -LsSf --retry 3 https://astral.sh/uv/install.sh \
        | env UV_INSTALL_DIR="${dir}" UV_NO_MODIFY_PATH=1 sh >/dev/null \
        || die "could not install uv into ${dir}."
    [[ -x "${dir}/uv" ]] || die "uv install finished but ${dir}/uv is missing."
    echo "${dir}/uv"
}

# Resolve vllm-torchtpu==<version> for the supported platform (CPython 3.12,
# x86_64 Linux, glibc >= 2.31) into <out_file>, passing any extra uv flags.
resolve_vllm_torchtpu() {
    local uv_bin="$1" version="$2" out_file="$3"
    shift 3
    local req_file
    req_file="$(dirname "${out_file}")/req.in"
    echo "vllm-torchtpu==${version}" > "${req_file}"
    "${uv_bin}" pip compile "${req_file}" --no-config --quiet \
        --python-version 3.12 --python-platform x86_64-manylinux_2_31 \
        --index-url https://pypi.org/simple \
        "$@" -o "${out_file}"
}

# Log in to Docker Hub inside a private <config_dir> and unset the secret
# token so no child process inherits it.
dockerhub_login() {
    local config_dir="$1" username="${2:-${RELEASE_DOCKERHUB_USERNAME}}"
    { set +x; } 2>/dev/null # Never trace the token into the build log.
    : "${DOCKERHUB_TOKEN_VLLM_TORCHTPU:?DOCKERHUB_TOKEN_VLLM_TORCHTPU must be set}"
    printf '%s' "${DOCKERHUB_TOKEN_VLLM_TORCHTPU}" \
        | DOCKER_CONFIG="${config_dir}" docker login -u "${username}" --password-stdin >/dev/null \
        || die "Docker Hub login failed for ${username}."
    unset DOCKERHUB_TOKEN_VLLM_TORCHTPU
}

# The digest part of <repo>@sha256:<hex>.
digest_of() {
    echo "${1##*@}"
}

# Push <image:tag> and print the digest reference the registry gave it. Push
# output goes to stderr, so `ref="$(push_and_digest ...)"` gets only the ref.
# It runs inside $(...), where set -e is off, so every step dies on failure.
push_and_digest() {
    local image_tag="$1" ref
    docker push "${image_tag}" >&2 || die "pushing ${image_tag} failed."
    ref="$(docker inspect --format '{{range .RepoDigests}}{{println .}}{{end}}' "${image_tag}" \
        | grep -m 1 "^${image_tag%:*}@sha256:")" \
        || die "no ${image_tag%:*} digest after the push."
    echo "${ref}"
}

# Build <target> as <image:tag> (more build_image.sh arguments after it), then
# push_and_digest it.
build_and_push() {
    local target="$1" image_tag="$2"
    shift 2
    ./docker/build_image.sh --target "${target}" -t "${image_tag}" "$@" >&2 \
        || die "building ${image_tag} failed."
    push_and_digest "${image_tag}"
}

# Copy <src> (a digest reference) to every tag after it. --prefer-index=false
# copies the manifest as it is, so each tag serves <src>'s exact digest.
copy_by_digest() {
    local src="$1" tag args=()
    shift
    for tag in "$@"; do
        args+=(--tag "${tag}")
    done
    docker buildx imagetools create --prefer-index=false "${args[@]}" "${src}"
}

# The manifest digest the registry serves for <ref>. {{json .Manifest}}, not
# {{.Manifest.Digest}}, which older buildx prints as a table.
registry_digest() {
    docker buildx imagetools inspect "$1" --format '{{json .Manifest}}' \
        | python3 -c 'import json, sys; print(json.load(sys.stdin)["digest"])'
}

# The value of label <key> on image <ref>: nothing if the image does not exist
# or has no such label. Any other failure to read it (auth, network, a bad
# response) dies, so a caller can never mistake "could not read" for "none".
# Handles both a single-platform image and an index.
image_label() {
    local ref="$1" key="$2" out err
    err="$(mktemp)"
    if ! out="$(docker buildx imagetools inspect "${ref}" --format '{{json .Image}}' 2>"${err}")"; then
        if grep -qiE ": not found$|manifest unknown|name unknown|NOT_FOUND|404 Not Found" "${err}"; then
            rm -f "${err}"
            return 0
        fi
        cat "${err}" >&2
        rm -f "${err}"
        die "cannot read ${ref} to check its ${key}."
    fi
    rm -f "${err}"
    printf '%s' "${out}" | python3 -c '
import json, sys
data = json.load(sys.stdin)
images = [data] if "config" in data or "rootfs" in data else list(data.values())
labels = (images[0].get("config") or {}).get("Labels") or {} if images else {}
print(labels.get(sys.argv[1], ""))
' "${key}" || die "cannot parse the labels of ${ref}."
}

# How commit <new> orders against commit <current> in this checkout's history:
# prints "first" (no <current>), "same", "newer" or "older", and dies on
# diverged histories or a commit it can't fetch. Unshallows a shallow checkout
# first, since ordering needs the history between the two.
commit_order() {
    local new="$1" current="$2"
    if [[ -z "${current}" ]]; then
        echo first
        return 0
    fi
    if [[ "${current}" == "${new}" ]]; then
        echo same
        return 0
    fi
    if [[ "$(git rev-parse --is-shallow-repository)" == "true" ]]; then
        git fetch --quiet --unshallow origin >&2 \
            || die "cannot unshallow the checkout to order ${current} against ${new}."
    fi
    if ! git cat-file -e "${current}^{commit}" 2>/dev/null; then
        git fetch --quiet origin "${current}" >&2 \
            || die "cannot fetch ${current} to order it against ${new}."
    fi
    if git merge-base --is-ancestor "${current}" "${new}"; then
        echo newer
    elif git merge-base --is-ancestor "${new}" "${current}"; then
        echo older
    else
        die "${current} and ${new} are on diverged histories."
    fi
}
