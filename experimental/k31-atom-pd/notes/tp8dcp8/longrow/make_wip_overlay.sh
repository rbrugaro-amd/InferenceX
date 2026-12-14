#!/bin/bash
# make_wip_overlay.sh <aiter worktree> <out dir>: an aiter overlay (mounts.env with AITER_EXTRA_MOUNTS) that mounts the
# worktree's aiter/ files that differ from the image commit b1bf2baa8, copied from the working tree (uncommitted edits
# included) into <out dir>, so later edits do not reach a running job. For iteration only; the committed overlay comes
# from driver/make_aiter_overlay.sh.
WT=$1; OUT=$2; BASE=b1bf2baa8
mkdir -p $OUT; m=""
for f in $(git -C $WT diff --name-only $BASE -- aiter); do
  mkdir -p $OUT/$(dirname $f); cp $WT/$f $OUT/$f; m="$m -v $OUT/$f:/app/aiter-test/$f:ro"; done
echo "AITER_EXTRA_MOUNTS=\"$m\"" > $OUT/mounts.env
echo "$(git -C $WT rev-parse HEAD)+wip($(git -C $WT diff --stat | tail -1 | tr -s ' ')) over $BASE" > $OUT/SOURCE_COMMIT
cat $OUT/mounts.env
