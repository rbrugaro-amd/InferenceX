#!/bin/bash
# make_overlay.sh <worktree> <image_commit> <out_dir>: every atom/ file that differs between the image's ATOM commit
# and the worktree's HEAD, copied to <out_dir>/atom/..., with BASE_MD5 (the image's copy, or "new") and mounts.env.
set -eo pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
source $INFX_REPO/benchmarks/check_env.sh
TREE=$1; BASE=$2; OUT=$3
check_env_vars TREE BASE OUT
[ ! -e $OUT ] || { echo "make_overlay.sh: $OUT exists"; exit 2; }
G="git -c gc.auto=0 -C $TREE"
mkdir -p $OUT; : > $OUT/BASE_MD5; mounts=""
for f in $($G diff --name-only --diff-filter=AM $BASE HEAD -- atom); do
  mkdir -p $OUT/$(dirname $f); $G show HEAD:$f > $OUT/$f
  if $G cat-file -e $BASE:$f 2>/dev/null; then m=$($G show $BASE:$f | md5sum | cut -d' ' -f1); else m=new; fi
  echo "$m  /app/ATOM/$f" >> $OUT/BASE_MD5
  mounts="$mounts -v $OUT/$f:/app/ATOM/$f:ro"
done
deleted=$($G diff --name-only --diff-filter=D $BASE HEAD -- atom)
[ -z "$deleted" ] || { echo "make_overlay.sh: files deleted since $BASE cannot be overlaid: $deleted"; exit 2; }
echo "OVERLAY_MOUNTS=\"$mounts\"" > $OUT/mounts.env
echo "$($G rev-parse HEAD) $($G rev-parse --abbrev-ref HEAD) over $BASE" > $OUT/SOURCE_COMMIT
echo "$OUT: $(wc -l < $OUT/BASE_MD5) files ($(grep -c '^new' $OUT/BASE_MD5) new)"
