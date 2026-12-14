#!/bin/bash
# run_bench.sh [OUT_DIR]: offload side-stream priority microbenchmark, one GPU (GPU=<index>, default 0), ~10 min.
# Arms (one process each, same container): default / high / default+GPU_MAX_HW_QUEUES=8 (+ high with
# DEBUG_HIP_IGNORE_STREAM_PRIORITY=0 if this HIP has that flag) / forward on the null stream (mapping check).
# Queue on an idle node:  echo "GPU=0 bash $PWD/run_bench.sh" | /shared_nfs/rbrugaro/infx_k31_atom/runner/q <role> offload-prio-bench
set -o pipefail
W=/shared_nfs/rbrugaro/infx_k31_atom; D=$W/driver/offload_prio; IMG=${IMG:-infx-k31-atom-prefill:main-pp}
OUT=${1:-$W/runs/$(date -u +%Y%m%dT%H%MZ)_offload-stream-prio-bench}; mkdir -p $OUT; GPU=${GPU:-0}; DUR=${DUR:-80}
echo "node $(hostname) gpu $GPU out $OUT $(date -u +%FT%TZ)"
[ "${FORCE:-0}" = 1 ] || { docker ps --format "{{.Names}}" | grep -v -e crusoe-amd-exporter && { echo "containers running on this node (FORCE=1 to run anyway): refusing"; exit 3; }; }
timeout 1500 docker run --rm --name infx-offload-prio-bench --network host --ipc host --security-opt seccomp=unconfined \
  --device /dev/kfd --device /dev/dri --group-add video -v /shared_nfs:/shared_nfs \
  -e HIP_VISIBLE_DEVICES=$GPU -e HSA_USERPTR_FOR_PAGED_MEM=0 -e HSA_SVM_FOR_PAGED_MEM=0 -e PYTHONDONTWRITEBYTECODE=1 \
  --entrypoint bash $IMG -c "
set -x
B='python3 $D/stream_prio_bench.py --duration-s $DUR'
lib=\$(ls /opt/rocm/lib/libamdhip64.so* | head -1); cat /opt/rocm/.info/version 2>/dev/null
\$B --arm A1-default-fwd4                     --priority default --out $OUT/A1.json
\$B --arm A2-high-fwd4                        --priority high    --out $OUT/A2.json
GPU_MAX_HW_QUEUES=8 \$B --arm A3-default-hwq8-fwd4 --priority default --out $OUT/A3.json
if strings \$lib | grep -qx DEBUG_HIP_IGNORE_STREAM_PRIORITY; then
  DEBUG_HIP_IGNORE_STREAM_PRIORITY=0 \$B --arm A4-high-noignore-fwd4 --priority high --out $OUT/A4.json; fi
\$B --arm A5-default-fwdnull --priority default --fwd-null-stream --out $OUT/A5.json
" 2>&1 | tee $OUT/bench.log
grep -E "^A[0-9]-" $OUT/bench.log > $OUT/summary.txt; cat $OUT/summary.txt
