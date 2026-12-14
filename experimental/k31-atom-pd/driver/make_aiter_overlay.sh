#!/bin/bash
# make_aiter_overlay.sh <aiter_repo> <image_commit> <head> <out_dir>: the aiter twin of make_overlay.sh. Every aiter/ and
# csrc/ file that differs between the image's aiter commit and <head>, copied to <out_dir>/<path>, with BASE_MD5 (the
# image's copy, or "new"; paths under /app/aiter-test as check_overlay_base.sh expects), SOURCE_COMMIT and a mounts.env
# defining AITER_EXTRA_MOUNTS. op_tests/ files are copied too (run them from the overlay dir) but not mounted.
# A changed csrc/ file only takes effect once its JIT module is rebuilt in the container (see the overlay's README).
set -eo pipefail
REPO=$1; BASE=$2; HEAD=$3; OUT=$4
for v in REPO BASE HEAD OUT; do [ -n "${!v}" ] || { echo "usage: make_aiter_overlay.sh <aiter_repo> <image_commit> <head> <out_dir>"; exit 2; }; done
[ ! -e $OUT ] || { echo "make_aiter_overlay.sh: $OUT exists"; exit 2; }
G="git -c gc.auto=0 -C $REPO"
deleted=$($G diff --name-only --diff-filter=D $BASE $HEAD -- aiter csrc)
[ -z "$deleted" ] || { echo "make_aiter_overlay.sh: files deleted since $BASE cannot be overlaid: $deleted"; exit 2; }
mkdir -p $OUT; : > $OUT/BASE_MD5; mounts=""
for f in $($G diff --name-only --diff-filter=AM $BASE $HEAD -- aiter csrc); do
  mkdir -p $OUT/$(dirname $f); $G show $HEAD:$f > $OUT/$f
  if $G cat-file -e $BASE:$f 2>/dev/null; then m=$($G show $BASE:$f | md5sum | cut -d' ' -f1); else m=new; fi
  echo "$m  /app/aiter-test/$f" >> $OUT/BASE_MD5
  mounts="$mounts -v $OUT/$f:/app/aiter-test/$f:ro"
done
for f in $($G diff --name-only --diff-filter=AM $BASE $HEAD -- op_tests); do
  mkdir -p $OUT/$(dirname $f); $G show $HEAD:$f > $OUT/$f
done
echo "AITER_EXTRA_MOUNTS=\"$mounts\"" > $OUT/mounts.env
echo "$($G rev-parse $HEAD) over $($G rev-parse $BASE)" > $OUT/SOURCE_COMMIT
echo "$OUT: $(wc -l < $OUT/BASE_MD5) mounted files ($(grep -c '^new' $OUT/BASE_MD5) new)"
