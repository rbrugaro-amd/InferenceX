#!/bin/bash
# rocprof_queues.sh [OUT_DIR]: which HW queue the pack kernel (index_select gather) and the forward GEMMs run on,
# default vs high priority (and GPU_MAX_HW_QUEUES=8). Short (3 x ~40 s) rocprofv3 kernel + memcpy traces, one GPU.
set -o pipefail
W=/shared_nfs/rbrugaro/infx_k31_atom; D=$W/driver/offload_prio; IMG=${IMG:-infx-k31-atom-prefill:main-pp}
OUT=${1:-$W/runs/$(date -u +%Y%m%dT%H%MZ)_offload-stream-prio-rocprof}; mkdir -p $OUT; GPU=${GPU:-0}
[ "${FORCE:-0}" = 1 ] || { docker ps --format "{{.Names}}" | grep -v -e crusoe-amd-exporter && { echo "containers running on this node (FORCE=1 to run anyway): refusing"; exit 3; }; }
timeout 900 docker run --rm --name infx-offload-prio-rocprof --network host --ipc host --security-opt seccomp=unconfined \
  --device /dev/kfd --device /dev/dri --group-add video -v /shared_nfs:/shared_nfs \
  -e HIP_VISIBLE_DEVICES=$GPU -e HSA_USERPTR_FOR_PAGED_MEM=0 -e HSA_SVM_FOR_PAGED_MEM=0 -e PYTHONDONTWRITEBYTECODE=1 \
  --entrypoint bash $IMG -c "
set -x
B='python3 $D/stream_prio_bench.py --warmup-s 5 --duration-s 15 --target-ms 500'
P='rocprofv3 --kernel-trace --memory-copy-trace --output-format csv'
for arm in default high; do
  \$P -d $OUT/\$arm -o \$arm -- \$B --arm rp-\$arm --priority \$arm --out $OUT/\$arm.json
done
GPU_MAX_HW_QUEUES=8 \$P -d $OUT/hwq8 -o hwq8 -- \$B --arm rp-hwq8 --priority default --out $OUT/hwq8.json
# Queue selection as HIP logs it (stream priority, HW queue chosen per stream), 1 short run.
AMD_LOG_LEVEL=4 \$B --arm log-high --priority high --warmup-s 2 --duration-s 3 --out $OUT/log-high.json 2>&1 \
  | grep -iE 'priority|hw ?queue|HWq|SWq|acquireQueue' | head -200 > $OUT/amd_log_queues.txt
for arm in default high hwq8; do python3 $D/queue_map.py \$(find $OUT/\$arm -name '*kernel_trace.csv' | head -1) | tee $OUT/\$arm.queues.txt; done
" 2>&1 | tee $OUT/rocprof.log
