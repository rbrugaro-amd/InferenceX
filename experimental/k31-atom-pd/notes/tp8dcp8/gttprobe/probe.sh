#!/bin/bash
# probe.sh <out dir>: GTT host-tier capacity/NUMA placement probe on an idle node (runs on the host via the runner).
# A: 8 ranks x 144 GiB, default NUMA policy.  B: 8 ranks x 144 GiB, ranks on NUMA-1 GPUs under numactl --membind=1.
set -u; O=$1; mkdir -p $O; W=/shared_nfs/rbrugaro/infx_k31_atom; P=$W/notes/tp8dcp8/gttprobe
IMG=infx-k31-atom-nightly:20261204
exec > $O/probe.log 2>&1
echo "host $(hostname) $(date -u +%FT%TZ)"; docker ps --format "{{.Names}}"
rocm-smi --showtoponuma 2>/dev/null | grep -i "numa node" | head -8
numa() { echo "--- $1"; numactl -H | grep -E "node [01] (size|free)"; grep -E "^(MemFree|Cached|Unevictable|Mlocked)" /proc/meminfo; }
# drop this host's page cache for the big model files we own (posix_fadvise DONTNEED; no root needed)
python3 - <<'PY'
import glob, os
n = 0
for f in glob.glob("/shared_nfs/huggingface_models/Kimi-K3.1-Pro/*") + glob.glob("/shared_nfs/rbrugaro/n7_images/*.tar"):
    try:
        fd = os.open(f, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd); n += 1
    except OSError: pass
print("fadvise DONTNEED on", n, "files")
PY
numa baseline
run() {  # run <membind 0|1> <GiB per rank> <name>: GPUs 0-3 in a default container; GPUs 4-7 in one with --cpuset-mems=<1 if membind else default>
  mk=$1; gib=$2; name=$3
  docker rm -f gttprobe0 gttprobe1 >/dev/null 2>&1
  c1=""; [ "$mk" = 1 ] && c1="--cpuset-mems=1 --cpuset-cpus=$(cat /sys/devices/system/node/node1/cpulist)"
  for k in 0 1; do
    extra=""; [ $k = 1 ] && extra="$c1"
    docker run -d --name gttprobe$k $extra --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
      --security-opt seccomp=unconfined -v $W:$W -e HSA_USERPTR_FOR_PAGED_MEM=0 -e HSA_SVM_FOR_PAGED_MEM=0 \
      --entrypoint sleep $IMG infinity >/dev/null || echo "docker run gttprobe$k failed"
  done
  t0=$(date +%s)
  for g in 0 1 2 3 4 5 6 7; do
    k=0; [ $g -ge 4 ] && k=1
    docker exec -d gttprobe$k bash -c "python3 $P/alloc.py $g $gib 16 240 $O/${name}_gpu$g.json > $O/${name}_gpu$g.log 2>&1"
  done
  for i in $(seq 1 60); do sleep 10; n=$(ls $O/${name}_gpu*.json 2>/dev/null | wc -l); [ $n -ge 8 ] && break; done
  echo "=== $name: $n/8 ranks done in $(( $(date +%s) - t0 )) s"; numa "$name held"
  for f in $O/${name}_gpu*.json; do python3 -c "import json;d=json.load(open('$f'));print(d['gpu'],d['allocated'],'GiB',[c.get('s',c.get('error')) for c in d['chunks']],'h2d',d['h2d_1gib_s'])"; done
  for f in $O/${name}_gpu*.log; do [ -s $f ] && { echo "log $f"; tail -3 $f; }; done
  docker rm -f gttprobe0 gttprobe1 >/dev/null 2>&1; sleep 20; numa "$name released"
}
run 0 144 A_default
run 1 144 B_membind1
echo "done $(date -u +%FT%TZ)"
