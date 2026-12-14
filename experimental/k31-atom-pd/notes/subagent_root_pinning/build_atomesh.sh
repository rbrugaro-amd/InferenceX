#!/bin/bash
# build_atomesh.sh [branch-worktree] [out-dir]: on a node (runner queue), NOT the login node.
# Runs the dp_sticky / session-affinity unit tests and a release build of atomesh inside the prefill image (it ships
# rustup + cargo, used by its own atomesh build), then copies the binary to <out-dir> for the router to exec from NFS.
#   q <role> build-atomesh < build_atomesh.sh      (any idle allocation; it never touches a running server)
set -euo pipefail
W=/shared_nfs/rbrugaro/infx_k31_atom
SRC=${1:-$W/scratch/mesh-inherit-ep}
OUT=${2:-$W/src/atomesh-inherit-ep}
. $W/driver/spur.env                                  # IMG_PREFILL
TGT=/tmp/atomesh-target-$(id -u)                      # node-local cargo target dir (reused across builds)
mkdir -p $TGT $OUT
REV=$(git -C $SRC -c gc.auto=0 rev-parse --short HEAD)
docker run --rm --network host -v /shared_nfs:/shared_nfs -v $TGT:/target -e CARGO_TARGET_DIR=/target \
  --entrypoint bash $IMG_PREFILL -c "
    set -e; export PATH=/root/.cargo/bin:\$PATH; cd $SRC/atom/mesh
    cargo --version
    time cargo test --release --lib policies:: 2>&1 | tail -40
    time cargo build --release --bin atomesh
    /target/release/atomesh --version"
cp $TGT/release/atomesh $OUT/atomesh.$REV && ln -sfn atomesh.$REV $OUT/atomesh
sha256sum $OUT/atomesh.$REV | tee $OUT/atomesh.$REV.sha256
echo "built $SRC@$REV -> $OUT/atomesh"
