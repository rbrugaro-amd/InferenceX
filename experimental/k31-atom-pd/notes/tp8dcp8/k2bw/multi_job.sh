#!/bin/bash
# multi_job.sh <spec>: run k2_bench_job.sh once per spec line "<label> <tree> [ENV=VAL ...]", holding the node-177 lock
# (taken by the caller) until the last one ends.
source /shared_nfs/rbrugaro/infx_k31_atom/notes/tp8dcp8/k2bw/lock.sh
trap 'drop_lock' EXIT
while read -r line; do
  [ -z "$line" ] && continue; case $line in \#*) continue ;; esac
  KEEP_LOCK=1 bash /shared_nfs/rbrugaro/infx_k31_atom/notes/tp8dcp8/k2bw/k2_bench_job.sh $line
done < $1
