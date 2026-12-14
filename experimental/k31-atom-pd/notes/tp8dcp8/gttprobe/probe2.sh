#!/bin/bash
# probe2.sh <out dir>: one container, GPUs 4-7 x 144 GiB with an in-process NUMA policy (C: set_mempolicy bind node 1, D: CPU affinity only).
set -u; O=$1; mkdir -p $O; W=/shared_nfs/rbrugaro/infx_k31_atom; P=$W/notes/tp8dcp8/gttprobe; IMG=infx-k31-atom-nightly:20261204
exec > $O/probe2.log 2>&1
numa() { echo "--- $1"; numactl -H | grep -E "node [01] free"; }
for mode in bind affinity; do
  docker rm -f gttprobe2 >/dev/null 2>&1
  docker run -d --name gttprobe2 --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
    --security-opt seccomp=unconfined -v $W:$W -e HSA_USERPTR_FOR_PAGED_MEM=0 -e HSA_SVM_FOR_PAGED_MEM=0 --entrypoint sleep $IMG infinity >/dev/null
  numa "$mode before"; t0=$(date +%s)
  for g in 4 5 6 7; do docker exec -d gttprobe2 bash -c "python3 $P/alloc_pol.py $mode 1 $g 144 16 120 $O/${mode}_gpu$g.json > $O/${mode}_gpu$g.log 2>&1"; done
  for i in $(seq 1 40); do sleep 10; [ $(ls $O/${mode}_gpu*.json 2>/dev/null | wc -l) -ge 4 ] && break; done
  echo "=== $mode: $(ls $O/${mode}_gpu*.json 2>/dev/null | wc -l)/4 in $(( $(date +%s) - t0 )) s"; numa "$mode held"
  for f in $O/${mode}_gpu*.log; do [ -s $f ] && tail -2 $f; done
  docker rm -f gttprobe2 >/dev/null 2>&1; sleep 15
done
numa end
