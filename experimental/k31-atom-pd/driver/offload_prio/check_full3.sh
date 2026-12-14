#!/bin/bash
# check_full3.sh: CPU-only, no GPU touched (no /dev/kfd in the container). (1) check_overlay_base for full3 against the
# prefill image, (2) the image's HIP/ROCm and torch versions + whether its libamdhip64 knows DEBUG_HIP_IGNORE_STREAM_PRIORITY,
# (3) the branch's unit tests (GPU tests skip). Run on any runner node that has infx-k31-atom-prefill:main-pp loaded.
W=/shared_nfs/rbrugaro/infx_k31_atom; IMG=${IMG:-infx-k31-atom-prefill:main-pp}
T=$W/scratch/upstream/wt-offload-stream-prio
echo "node $(hostname) $(date -u +%FT%TZ)"
docker image inspect $IMG >/dev/null 2>&1 || { echo "image $IMG not on this node"; exit 3; }
bash $W/driver/check_overlay_base.sh $IMG $W/src/overlay-k31-prefill-dspark-full2 $W/src/overlay-k31-prefill-dspark-full3; rc=$?
docker run --rm --network none --entrypoint bash $IMG -c '
  cat /opt/rocm/.info/version 2>/dev/null; hipconfig --version 2>/dev/null; echo
  python3 -c "import torch; print(\"torch\", torch.__version__, \"hip\", torch.version.hip)"
  lib=$(ls /opt/rocm/lib/libamdhip64.so* 2>/dev/null | head -1); echo "lib $lib"
  for k in DEBUG_HIP_IGNORE_STREAM_PRIORITY DEBUG_HIP_DYNAMIC_QUEUES GPU_MAX_HW_QUEUES; do
    printf "%s: " $k; strings $lib | grep -c "^$k\$"; done'
timeout 900 docker run --rm --network none -v /shared_nfs:/shared_nfs -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=$T \
  --entrypoint bash $IMG -c "cd $T && python3 -m pytest -p no:cacheprovider -q -rs \
  tests/test_offload_stream_priority.py tests/test_offload_transfer_timing.py \
  tests/test_offload_transfer_instrumentation.py tests/test_dense_offload_connector.py \
  tests/test_offload_async_host_copy.py tests/test_offload_batch_block_ids.py 2>&1 | tail -25"
exit $rc
