#!/bin/bash
# build.sh <push: true|false>; tag = infx-k31-atom-<BASE_TAG>-<commit of this branch>.
set -eo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../../../inferencex-e2e/benchmarks/check_env.sh"
PUSH=$1
set -a; source "$HERE/build.env"; set +a
check_env_vars PUSH BASE_IMAGE BASE_TAG ATOM_BASE_COMMIT AITER_BASE_COMMIT AMD_KERNELS_REPO AMD_KERNELS_COMMIT \
  MOONCAKE_REF MOONCAKE_GO_VERSION MOONCAKE_GO_SHA256 REPO

# Everything the image is built from must be committed; the tag names the last commit that changed any of it.
CTX=$(cd "$HERE/.." && pwd)
INPUTS="image/Dockerfile image/build.env image/patches image/scripts image/tools tuned"
if [ -n "$(git -C "$CTX" status --porcelain -- $INPUTS)" ]; then echo "uncommitted changes in $INPUTS" >&2; exit 1; fi
REV=$(git -C "$CTX" log -1 --format=%h --abbrev=9 -- $INPUTS)
TAG="$REPO:infx-k31-atom-$BASE_TAG-$REV"

docker build -f "$HERE/Dockerfile" -t "$TAG" \
  --build-arg BASE_IMAGE --build-arg ATOM_BASE_COMMIT --build-arg AITER_BASE_COMMIT \
  --build-arg AMD_KERNELS_REPO --build-arg AMD_KERNELS_COMMIT --build-arg MOONCAKE_REF \
  --build-arg MOONCAKE_GO_VERSION --build-arg MOONCAKE_GO_SHA256 \
  --label org.opencontainers.image.title="Kimi-K3.1-Pro FP4 ATOM P/D (InferenceX)" \
  --label org.opencontainers.image.base.name="$BASE_IMAGE" \
  --label org.opencontainers.image.source=https://github.com/rbrugaro-amd/InferenceX \
  --label org.opencontainers.image.revision="$(git -C "$CTX" rev-parse "$REV")" \
  --label infx.atom.base="$ATOM_BASE_COMMIT" --label infx.aiter.base="$AITER_BASE_COMMIT" \
  --label infx.amd_kernels.commit="$AMD_KERNELS_COMMIT" --label infx.mooncake="$MOONCAKE_REF" \
  "$CTX"
echo "built $TAG id $(docker image inspect --format '{{.Id}}' "$TAG")"
if [ "$PUSH" = true ]; then
  docker push "$TAG"
  echo "pushed $(docker image inspect --format '{{index .RepoDigests 0}}' "$TAG")"
fi
